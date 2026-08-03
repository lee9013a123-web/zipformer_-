from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audio import MicrophoneFrames, frame_audio, list_input_devices, read_audio
from .config import Settings
from .pipeline import Transcript, TranscriptionPipeline


def _settings(args: argparse.Namespace) -> Settings:
    return Settings(
        model_dir=Path(args.model_dir),
        icefall_dir=Path(args.icefall_dir),
        asr_device=args.device,
        cpu_threads=args.cpu_threads,
        vad_threshold=args.vad_threshold,
        min_silence_ms=args.min_silence_ms,
        max_speech_s=args.max_speech_s,
    )


def _emit(transcript: Transcript) -> None:
    print(json.dumps(transcript.as_dict(), ensure_ascii=False), flush=True)


def _run_file(args: argparse.Namespace) -> int:
    pipeline = TranscriptionPipeline.create(_settings(args))
    for frame in frame_audio(read_audio(args.path)):
        for transcript in pipeline.process(frame):
            _emit(transcript)
    for transcript in pipeline.flush():
        _emit(transcript)
    return 0


def _run_mic(args: argparse.Namespace) -> int:
    pipeline = TranscriptionPipeline.create(_settings(args))
    print("마이크 수신 중입니다. 종료하려면 Ctrl+C를 누르세요.", file=sys.stderr)
    mic_device = args.mic_device
    if isinstance(mic_device, str) and mic_device.isdigit():
        mic_device = int(mic_device)
    try:
        with MicrophoneFrames(device=mic_device) as frames:
            for frame in frames:
                for transcript in pipeline.process(frame):
                    _emit(transcript)
    except KeyboardInterrupt:
        pass
    for transcript in pipeline.flush():
        _emit(transcript)
    return 0


def _doctor(args: argparse.Namespace) -> int:
    settings = _settings(args)
    problems: list[str] = []
    try:
        settings.validate_files()
    except FileNotFoundError as exc:
        problems.append(str(exc))

    try:
        import torch

        torch_status = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        torch_status = {"error": str(exc)}
        problems.append(f"PyTorch import 실패: {exc}")

    try:
        devices = list_input_devices()
    except Exception as exc:
        devices = []
        problems.append(f"마이크 검색 실패: {exc}")

    print(
        json.dumps(
            {"ok": not problems, "torch": torch_status, "input_devices": devices, "problems": problems},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if not problems else 1


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(_settings(args)), host=args.host, port=args.port, workers=1)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyTorch VAD -> Korean Zipformer STT")
    parser.add_argument("--model-dir", default="models/pytorch/zipformer-ko")
    parser.add_argument("--icefall-dir", default="third_party/icefall")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=Settings().cpu_threads)
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--min-silence-ms", type=int, default=500)
    parser.add_argument("--max-speech-s", type=float, default=15.0)

    subparsers = parser.add_subparsers(dest="command", required=True)
    mic = subparsers.add_parser("mic", help="서버에 연결된 마이크를 실시간 전사")
    mic.add_argument("--mic-device", default=None)
    mic.set_defaults(handler=_run_mic)

    audio_file = subparsers.add_parser("file", help="오디오 파일로 동일 파이프라인 검증")
    audio_file.add_argument("path", type=Path)
    audio_file.set_defaults(handler=_run_file)

    serve = subparsers.add_parser("serve", help="PCM WebSocket 서버 실행")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_serve)

    doctor = subparsers.add_parser("doctor", help="모델/GPU/마이크 상태 점검")
    doctor.set_defaults(handler=_doctor)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
