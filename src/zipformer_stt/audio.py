from __future__ import annotations

import queue
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE, VAD_CHUNK_SAMPLES


def frame_audio(samples: np.ndarray) -> Iterator[np.ndarray]:
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    for start in range(0, samples.size, VAD_CHUNK_SAMPLES):
        frame = samples[start : start + VAD_CHUNK_SAMPLES]
        if frame.size < VAD_CHUNK_SAMPLES:
            frame = np.pad(frame, (0, VAD_CHUNK_SAMPLES - frame.size))
        yield frame.astype(np.float32, copy=False)


def read_audio(path: str | Path) -> np.ndarray:
    import soundfile as sf

    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if sample_rate == SAMPLE_RATE:
        return samples

    # File input is a diagnostic/offline path. TorchAudio gives a high quality
    # resample while the live microphone and WebSocket paths stay fixed at 16 kHz.
    import torch
    import torchaudio.functional as audio_functional

    waveform = torch.from_numpy(samples)
    return audio_functional.resample(waveform, sample_rate, SAMPLE_RATE).numpy()


class MicrophoneFrames:
    """PortAudio capture callback isolated from inference with a bounded queue."""

    def __init__(self, device: int | str | None = None, queue_seconds: int = 30) -> None:
        self.device = device
        self._frames: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=max(1, queue_seconds * SAMPLE_RATE // VAD_CHUNK_SAMPLES)
        )
        self._stream = None
        self._overflow: RuntimeError | None = None

    def __enter__(self) -> "MicrophoneFrames":
        import sounddevice as sd

        def callback(indata: np.ndarray, frames: int, _time: object, status: object) -> None:
            if status:
                # PortAudio's status is informational unless data actually backs up.
                print(f"[audio] {status}")
            if frames != VAD_CHUNK_SAMPLES:
                self._overflow = RuntimeError(f"예상하지 못한 마이크 frame size: {frames}")
                return
            try:
                self._frames.put_nowait(indata[:, 0].copy())
            except queue.Full:
                self._overflow = RuntimeError(
                    "오디오 큐가 30초 이상 밀렸습니다. GPU 처리량 또는 마이크 설정을 확인하세요."
                )

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=VAD_CHUNK_SAMPLES,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=callback,
        )
        self._stream.start()
        return self

    def __exit__(self, *_args: object) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            if self._overflow is not None:
                raise self._overflow
            try:
                yield self._frames.get(timeout=0.2)
            except queue.Empty:
                continue


def list_input_devices() -> list[dict[str, object]]:
    import sounddevice as sd

    result = []
    for index, device in enumerate(sd.query_devices()):
        if int(device["max_input_channels"]) > 0:
            result.append(
                {
                    "id": index,
                    "name": device["name"],
                    "channels": int(device["max_input_channels"]),
                    "default_sample_rate": int(device["default_samplerate"]),
                }
            )
    return result

