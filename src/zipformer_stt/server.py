from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .config import SAMPLE_RATE, VAD_CHUNK_SAMPLES, Settings
from .pipeline import TranscriptionPipeline
from .vad import SileroVadSegmenter
from .zipformer import ZipformerTranscriber


def create_app(settings: Settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.transcriber = await asyncio.to_thread(ZipformerTranscriber, settings)
        yield

    app = FastAPI(title="PyTorch Korean Zipformer STT", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, object]:
        transcriber: ZipformerTranscriber = app.state.transcriber
        return {
            "status": "ok",
            "sample_rate": SAMPLE_RATE,
            "frame_samples": VAD_CHUNK_SAMPLES,
            "vad_device": "cpu",
            "asr_device": transcriber.device_name,
        }

    @app.websocket("/ws/transcribe")
    async def transcribe(websocket: WebSocket) -> None:
        await websocket.accept()
        transcriber: ZipformerTranscriber = app.state.transcriber
        vad = await asyncio.to_thread(SileroVadSegmenter, settings)
        pipeline = TranscriptionPipeline(vad, transcriber)
        pending = bytearray()
        frame_bytes = VAD_CHUNK_SAMPLES * 2
        await websocket.send_json(
            {
                "type": "ready",
                "format": "pcm_s16le",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
            }
        )

        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("text"):
                    command = json.loads(message["text"])
                    if command.get("type") == "flush":
                        if len(pending) % 2:
                            raise ValueError("PCM16 입력 byte 수는 짝수여야 합니다.")
                        if pending:
                            pending.extend(b"\x00" * (frame_bytes - len(pending)))
                            raw = bytes(pending)
                            pending.clear()
                            frame = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                            for utterance in pipeline.vad.process(frame):
                                transcript = await asyncio.to_thread(
                                    pipeline.transcribe_utterance, utterance
                                )
                                await websocket.send_json(transcript.as_dict())
                        for transcript in await asyncio.to_thread(pipeline.flush):
                            await websocket.send_json(transcript.as_dict())
                    continue

                pending.extend(message.get("bytes") or b"")
                if len(pending) > SAMPLE_RATE * 2 * 30:
                    raise ValueError("한 WebSocket 메시지 버퍼가 30초를 초과했습니다.")
                while len(pending) >= frame_bytes:
                    raw = bytes(pending[:frame_bytes])
                    del pending[:frame_bytes]
                    frame = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    # VAD is sub-millisecond CPU work. Only a completed utterance
                    # enters to_thread for serialized model/GPU inference.
                    utterances = pipeline.vad.process(frame)
                    for utterance in utterances:
                        transcript = await asyncio.to_thread(
                            pipeline.transcribe_utterance, utterance
                        )
                        await websocket.send_json(transcript.as_dict())
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1011)

    return app
