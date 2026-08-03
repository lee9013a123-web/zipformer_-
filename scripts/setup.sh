#!/usr/bin/env bash
set -euo pipefail

DEVICE="auto"
SKIP_MODELS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) DEVICE="$2"; shift 2 ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV_DIR="$ROOT_DIR/.venv"
ICEFALL_DIR="$ROOT_DIR/third_party/icefall"

if [[ "$DEVICE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then DEVICE="cuda"; else DEVICE="cpu"; fi
fi
if [[ "$DEVICE" != "cpu" && "$DEVICE" != "cuda" ]]; then
  echo "--device must be auto, cpu, or cuda" >&2
  exit 2
fi

"$PYTHON_BIN" -m venv "$VENV_DIR"
PY="$VENV_DIR/bin/python"
"$PY" -m pip install --upgrade pip wheel setuptools

if [[ "$DEVICE" == "cuda" ]]; then
  "$PY" -m pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
  "$PY" -m pip install 'k2==1.24.4.dev20240606+cuda12.1.torch2.3.1' -f https://k2-fsa.github.io/k2/cuda.html
else
  "$PY" -m pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
  "$PY" -m pip install 'k2==1.24.4.dev20240606+cpu.torch2.3.1' -f https://k2-fsa.github.io/k2/cpu.html
fi

mkdir -p "$ROOT_DIR/third_party"
if [[ ! -d "$ICEFALL_DIR/.git" ]]; then
  git clone https://github.com/k2-fsa/icefall.git "$ICEFALL_DIR"
fi
git -C "$ICEFALL_DIR" fetch origin c13c7aa30b2845c2a6abfadaee2ebf98804d889b
git -C "$ICEFALL_DIR" checkout --detach c13c7aa30b2845c2a6abfadaee2ebf98804d889b

"$PY" -m pip install -r "$ICEFALL_DIR/requirements.txt"
"$PY" -m pip install -e "$ROOT_DIR"

if [[ "$SKIP_MODELS" -eq 0 ]]; then
  cd "$ROOT_DIR"
  "$PY" scripts/download_models.py
fi

echo "Setup complete ($DEVICE)."
echo "Run: $VENV_DIR/bin/zipformer-stt doctor"
