from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


SAMPLE_RATE = 16_000
VAD_CHUNK_SAMPLES = 512
MODEL_REPO = (
    "johnBamma/"
    "icefall-asr-ksponspeech-pruned-transducer-stateless7-streaming-2024-06-12"
)
ICEFALL_COMMIT = "c13c7aa30b2845c2a6abfadaee2ebf98804d889b"
MODEL_REVISION = "8e2fd3a070828ef7facba3cbb5c7f6013112a32e"


@dataclass(frozen=True, slots=True)
class Settings:
    model_dir: Path = Path("models/pytorch/zipformer-ko")
    icefall_dir: Path = Path("third_party/icefall")
    asr_device: Literal["auto", "cpu", "cuda"] = "auto"
    cpu_threads: int = max(1, min(4, (os.cpu_count() or 2) - 1))
    vad_threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 500
    max_speech_s: float = 15.0
    pre_roll_ms: int = 500
    post_roll_ms: int = 350
    decode_chunk_size: int = 32

    @property
    def checkpoint(self) -> Path:
        return self.model_dir / "pretrained.pt"

    @property
    def bpe_model(self) -> Path:
        return self.model_dir / "bpe.model"

    @property
    def recipe_dir(self) -> Path:
        return (
            self.icefall_dir
            / "egs"
            / "ksponspeech"
            / "ASR"
            / "pruned_transducer_stateless7_streaming"
        )

    def validate_files(self) -> None:
        missing = [
            path
            for path in (self.checkpoint, self.bpe_model, self.recipe_dir / "train.py")
            if not path.is_file()
        ]
        if missing:
            joined = "\n  - ".join(str(path) for path in missing)
            raise FileNotFoundError(
                "필수 PyTorch 모델/icefall 파일이 없습니다:\n"
                f"  - {joined}\n"
                "먼저 scripts/setup.sh(또는 scripts/setup.ps1)를 실행하세요."
            )


def resolve_asr_device(requested: str, cuda_available: bool) -> str:
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("--device cuda를 요청했지만 torch.cuda.is_available()이 false입니다.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"지원하지 않는 device: {requested}")
    return requested
