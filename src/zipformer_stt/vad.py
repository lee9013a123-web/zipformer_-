from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import SAMPLE_RATE, VAD_CHUNK_SAMPLES, Settings


class VadIterator(Protocol):
    def __call__(self, chunk: object, return_seconds: bool = False) -> dict | None: ...

    def reset_states(self) -> None: ...


@dataclass(frozen=True, slots=True)
class SpeechUtterance:
    samples: np.ndarray
    start_sample: int
    end_sample: int

    @property
    def start_seconds(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def end_seconds(self) -> float:
        return self.end_sample / SAMPLE_RATE


class AudioHistory:
    """Small absolute-position PCM ring used for VAD pre/post-roll extraction."""

    def __init__(self) -> None:
        self._chunks: deque[tuple[int, np.ndarray]] = deque()
        self.cursor = 0

    def append(self, samples: np.ndarray) -> None:
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1).copy()
        self._chunks.append((self.cursor, chunk))
        self.cursor += chunk.size

    def slice(self, start: int, end: int) -> np.ndarray:
        start = max(0, start)
        end = min(end, self.cursor)
        pieces: list[np.ndarray] = []
        for chunk_start, chunk in self._chunks:
            chunk_end = chunk_start + chunk.size
            if chunk_end <= start:
                continue
            if chunk_start >= end:
                break
            left = max(0, start - chunk_start)
            right = min(chunk.size, end - chunk_start)
            pieces.append(chunk[left:right])
        return np.concatenate(pieces).astype(np.float32, copy=False) if pieces else np.empty(0, np.float32)

    def prune_before(self, sample: int) -> None:
        while self._chunks:
            chunk_start, chunk = self._chunks[0]
            if chunk_start + chunk.size > sample:
                break
            self._chunks.popleft()


class SileroVadSegmenter:
    """Stateful CPU VAD that turns 512-sample frames into complete utterances."""

    def __init__(self, settings: Settings, iterator: VadIterator | None = None) -> None:
        self.settings = settings
        self._torch = None
        if iterator is None:
            import torch
            from silero_vad import VADIterator as SileroIterator
            from silero_vad import load_silero_vad

            model = load_silero_vad(onnx=False).to("cpu")
            iterator = SileroIterator(
                model,
                threshold=settings.vad_threshold,
                sampling_rate=SAMPLE_RATE,
                min_silence_duration_ms=settings.min_silence_ms,
                speech_pad_ms=0,
            )
            self._torch = torch

        self.iterator = iterator
        self.history = AudioHistory()
        self._segment_start: int | None = None
        self._speech_start: int | None = None
        self._minimum_next_start = 0
        self._pre_roll = settings.pre_roll_ms * SAMPLE_RATE // 1000
        self._post_roll = settings.post_roll_ms * SAMPLE_RATE // 1000
        self._min_speech = settings.min_speech_ms * SAMPLE_RATE // 1000
        self._max_speech = int(settings.max_speech_s * SAMPLE_RATE)

    def _iterator_input(self, chunk: np.ndarray) -> object:
        if self._torch is None:
            return chunk
        return self._torch.from_numpy(chunk)

    def process(self, chunk: np.ndarray) -> list[SpeechUtterance]:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size != VAD_CHUNK_SAMPLES:
            raise ValueError(f"VAD frame은 {VAD_CHUNK_SAMPLES} samples여야 합니다: {chunk.size}")

        self.history.append(chunk)
        event = self.iterator(self._iterator_input(chunk), return_seconds=False)
        completed: list[SpeechUtterance] = []

        if event and "start" in event and self._segment_start is None:
            self._speech_start = int(event["start"])
            self._segment_start = max(
                self._minimum_next_start,
                self._speech_start - self._pre_roll,
                0,
            )
            self._minimum_next_start = 0

        if self._speech_start is not None and self.history.cursor - self._speech_start >= self._max_speech:
            completed.append(self._finish(self.history.cursor))
            # A continuous long utterance starts again on the next VAD frame.
            # Do not overlap the forced 15-second chunks with pre-roll.
            self._minimum_next_start = self.history.cursor
            self.iterator.reset_states()
        elif event and "end" in event and self._segment_start is not None:
            speech_end = int(event["end"])
            if self._speech_start is not None and speech_end - self._speech_start >= self._min_speech:
                completed.append(self._finish(min(self.history.cursor, speech_end + self._post_roll)))
            else:
                self._clear_active()

        keep_from = self._segment_start
        if keep_from is None:
            keep_from = max(0, self.history.cursor - self._pre_roll)
        self.history.prune_before(keep_from)
        return completed

    def flush(self) -> list[SpeechUtterance]:
        if self._segment_start is None:
            return []
        if self._speech_start is None or self.history.cursor - self._speech_start < self._min_speech:
            self._clear_active()
            return []
        return [self._finish(self.history.cursor)]

    def reset(self) -> None:
        self.iterator.reset_states()
        self.history = AudioHistory()
        self._minimum_next_start = 0
        self._clear_active()

    def _finish(self, end: int) -> SpeechUtterance:
        assert self._segment_start is not None
        start = self._segment_start
        samples = self.history.slice(start, end)
        utterance = SpeechUtterance(samples=samples, start_sample=start, end_sample=end)
        self._clear_active()
        return utterance

    def _clear_active(self) -> None:
        self._segment_start = None
        self._speech_start = None
