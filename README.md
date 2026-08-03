# PyTorch 실시간 한국어 Zipformer STT

기존 `code/*.kt`는 Android + sherpa-onnx 구현입니다. 새 `src/zipformer_stt`는 같은 16 kHz 흐름을 서버용 Python/PyTorch로 재구성한 실행 경로입니다.

```text
마이크 / WebSocket PCM
        │ 16 kHz mono, 512 samples
        ▼
Silero VAD (PyTorch, CPU)
        │ 발화 단위 PCM + 500/350 ms pre/post-roll
        ▼
Streaming Zipformer Transducer (PyTorch, CUDA 우선)
        │
        ▼
한국어 최종 전사 JSON
```

## CPU/GPU 배치 결론

- VAD는 CPU에서 실행합니다. Silero는 32 ms 청크당 일반적으로 1 ms 미만인 약 2 MB 모델이라 GPU 전송과 상태 관리 비용이 더 큽니다. Zipformer가 GPU일 때 PyTorch CPU 스레드는 1개로 제한됩니다.
- Zipformer는 운영 서버에서 NVIDIA GPU가 통상적인 선택입니다. 약 79M 파라미터 FP32 모델이며, 코드는 `--device auto`일 때 CUDA를 먼저 선택합니다.
- GPU가 없으면 전체 파이프라인이 CPU로 동작합니다. 동시 요청이나 낮은 지연이 중요하면 GPU를 사용하세요. GPU 메모리는 최소 4 GB 이상을 권장합니다.
- 여러 WebSocket 연결은 VAD 상태를 각각 가지며, 큰 Zipformer 모델 하나만 공유합니다. GPU 추론은 잠금으로 직렬화되어 메모리 급증을 막습니다. 처리량 확장은 GPU별 프로세스 1개가 기본입니다.

## 모델

기존 ONNX 파일과 동일 계보인 KsponSpeech Streaming Zipformer v1을 사용합니다.

- Hugging Face: `johnBamma/icefall-asr-ksponspeech-pruned-transducer-stateless7-streaming-2024-06-12`
- 체크포인트: `exp/pretrained.pt` (약 1.27 GB)
- Hugging Face revision: `8e2fd3a070828ef7facba3cbb5c7f6013112a32e`
- 체크포인트 SHA256: `8c038290c1bbcb2351d8e1bb56a3635d0242c6c08c6b6dcd227262e6427c9301` (다운로드 시 자동 검증)
- 모델 소스: icefall merge commit `c13c7aa30b2845c2a6abfadaee2ebf98804d889b`
- VAD: `silero-vad` 패키지에 포함된 PyTorch JIT 모델

`pretrained.pt`는 pickle 기반이므로 임의 파일로 교체하지 말고 위 저장소의 고정 revision만 사용하세요.

## 설치

Linux GPU 서버(CUDA 12.1, Python 3.10 권장):

```bash
sudo apt-get install -y python3.10-venv git libportaudio2
bash scripts/setup.sh --device cuda
```

GPU가 없는 Linux 서버:

```bash
bash scripts/setup.sh --device cpu
```

Windows 로컬 CPU 검증(icefall 심볼릭 링크도 자동으로 일반 파일로 복원):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

설치 스크립트는 torch 2.3.1, 이에 정확히 맞는 k2 wheel, icefall commit을 고정하고 Hugging Face 모델을 `models/pytorch/zipformer-ko/`에 받습니다. 모델 다운로드를 나중에 하려면 `--skip-models` 또는 `-SkipModels`를 사용하세요.

## 실행

먼저 환경과 마이크를 확인합니다.

```bash
.venv/bin/zipformer-stt doctor
```

서버에 직접 연결된 마이크:

```bash
.venv/bin/zipformer-stt --device auto mic
```

오디오 파일로 동일한 VAD → 전사 경로를 검증할 수도 있습니다.

```bash
.venv/bin/zipformer-stt --device auto file sample.wav
```

WebSocket 서버:

```bash
.venv/bin/zipformer-stt --device auto serve --host 0.0.0.0 --port 8000
```

- 상태 확인: `GET /health`
- 전사 소켓: `WS /ws/transcribe`
- 입력: 16 kHz, mono, signed PCM16 little-endian binary. 메시지 경계는 자유롭습니다.
- 출력: `{"type":"transcript","text":"...","start":0.0,"end":2.4}`
- 남은 발화 마감: text frame `{"type":"flush"}`

실시간 오디오를 다루므로 uvicorn worker는 1로 고정했습니다. 여러 GPU를 쓰려면 GPU별 포트/프로세스를 띄우고 앞단에서 연결 단위로 분산하세요.

## 테스트

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall src scripts
```

VAD 경계, pre/post-roll, 짧은 잡음 제거, CPU/GPU 선택은 모델 다운로드 없이 단위 테스트할 수 있습니다. 실제 한국어 정확도 검증은 `file` 명령으로 수행합니다.
