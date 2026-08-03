from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import SAMPLE_RATE, Settings
from .vad import SileroVadSegmenter, SpeechUtterance


class Transcriber(Protocol):
    def transcribe(self, samples: np.ndarray) -> str: ...


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    start_seconds: float
    end_seconds: float

    def as_dict(self) -> dict[str, object]:
        return {
            "type": "transcript",
            "text": self.text,
            "start": round(self.start_seconds, 3),
            "end": round(self.end_seconds, 3),
        }


class TranscriptionPipeline:
    def __init__(self, vad: SileroVadSegmenter, transcriber: Transcriber) -> None:
        self.vad = vad
        self.transcriber = transcriber

    @classmethod
    def create(cls, settings: Settings, transcriber: Transcriber | None = None) -> "TranscriptionPipeline":
        if transcriber is None:
            from .zipformer import ZipformerTranscriber

            transcriber = ZipformerTranscriber(settings)
        return cls(SileroVadSegmenter(settings), transcriber)

    def process(self, chunk: np.ndarray) -> list[Transcript]:
        return [self.transcribe_utterance(utterance) for utterance in self.vad.process(chunk)]

    def flush(self) -> list[Transcript]:
        return [self.transcribe_utterance(utterance) for utterance in self.vad.flush()]

    def transcribe_utterance(self, utterance: SpeechUtterance) -> Transcript:
        text = self.transcriber.transcribe(utterance.samples)
        return Transcript(
            text=text,
            start_seconds=utterance.start_sample / SAMPLE_RATE,
            end_seconds=utterance.end_sample / SAMPLE_RATE,
        )
