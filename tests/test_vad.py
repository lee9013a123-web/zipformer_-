from __future__ import annotations

import unittest

import numpy as np

from zipformer_stt.config import Settings, VAD_CHUNK_SAMPLES
from zipformer_stt.pipeline import TranscriptionPipeline
from zipformer_stt.vad import SileroVadSegmenter


class FakeIterator:
    def __init__(self, events: dict[int, dict]) -> None:
        self.events = events
        self.calls = 0
        self.resets = 0

    def __call__(self, _chunk: object, return_seconds: bool = False) -> dict | None:
        assert not return_seconds
        self.calls += 1
        return self.events.get(self.calls)

    def reset_states(self) -> None:
        self.resets += 1


class RecordingTranscriber:
    def __init__(self) -> None:
        self.received: list[np.ndarray] = []

    def transcribe(self, samples: np.ndarray) -> str:
        self.received.append(samples)
        return "테스트"


def frame(value: float) -> np.ndarray:
    return np.full(VAD_CHUNK_SAMPLES, value, dtype=np.float32)


class VadPipelineTests(unittest.TestCase):
    def test_vad_adds_pre_and_post_roll(self) -> None:
        settings = Settings(pre_roll_ms=32, post_roll_ms=32, min_speech_ms=32)
        iterator = FakeIterator({2: {"start": 512}, 6: {"end": 2048}})
        vad = SileroVadSegmenter(settings, iterator=iterator)

        completed = []
        for value in range(6):
            completed.extend(vad.process(frame(float(value))))

        self.assertEqual(len(completed), 1)
        utterance = completed[0]
        self.assertEqual(utterance.start_sample, 0)
        self.assertEqual(utterance.end_sample, 2560)
        self.assertEqual(utterance.samples.size, 5 * VAD_CHUNK_SAMPLES)
        self.assertTrue(np.all(utterance.samples[:512] == 0))
        self.assertTrue(np.all(utterance.samples[-512:] == 4))

    def test_short_speech_is_discarded(self) -> None:
        settings = Settings(pre_roll_ms=0, post_roll_ms=0, min_speech_ms=250)
        iterator = FakeIterator({1: {"start": 0}, 3: {"end": 1024}})
        vad = SileroVadSegmenter(settings, iterator=iterator)

        completed = [item for _ in range(3) for item in vad.process(frame(1))]
        self.assertEqual(completed, [])

    def test_pipeline_transcribes_completed_utterance(self) -> None:
        settings = Settings(pre_roll_ms=0, post_roll_ms=0, min_speech_ms=1)
        vad = SileroVadSegmenter(
            settings,
            iterator=FakeIterator({1: {"start": 0}, 2: {"end": 512}}),
        )
        transcriber = RecordingTranscriber()
        pipeline = TranscriptionPipeline(vad, transcriber)

        self.assertEqual(pipeline.process(frame(1)), [])
        results = pipeline.process(frame(0))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "테스트")
        self.assertEqual(transcriber.received[0].size, VAD_CHUNK_SAMPLES)

    def test_forced_max_speech_chunks_do_not_overlap(self) -> None:
        settings = Settings(
            pre_roll_ms=32,
            post_roll_ms=0,
            min_speech_ms=1,
            max_speech_s=0.064,
        )
        vad = SileroVadSegmenter(
            settings,
            iterator=FakeIterator({1: {"start": 0}, 3: {"start": 1024}}),
        )

        completed = []
        for value in range(4):
            completed.extend(vad.process(frame(float(value))))

        self.assertEqual([(item.start_sample, item.end_sample) for item in completed], [(0, 1024), (1024, 2048)])


if __name__ == "__main__":
    unittest.main()
