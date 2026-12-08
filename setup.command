#!/bin/bash
# ShinyAudio setup for macOS (one time). Double-click in Finder.
cd "$(dirname "$0")" || exit 1
set -e
echo "============================================"
echo "  ShinyAudio setup (macOS)"
echo "============================================"

fail() { echo; echo "Setup FAILED - scroll up to see the error."; read -r -p "Press Enter to close..."; exit 1; }
trap fail ERR

if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] Installing uv (fast Python + package manager from astral.sh)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
else
  echo "[1/4] uv found."
fi

echo "[2/4] Creating Python 3.11 environment in ./env ..."
[ -d env ] || uv venv env --python 3.11

PY=env/bin/python
echo "[3/4] Installing PyTorch..."
if [ "$(uname -m)" = "arm64" ]; then
  echo "  Apple silicon detected - installing PyTorch with Apple GPU (MPS) support."
  uv pip install --python "$PY" torch torchaudio torchvision
else
  echo "  Intel Mac detected - newer PyTorch no longer supports Intel Macs."
  echo "  Installing the last supported version (2.2.2), CPU only. This may be slow."
  uv pip install --python "$PY" "torch==2.2.2" "torchaudio==2.2.2" "torchvision==0.17.2"
fi

echo "[4/4] Installing app packages..."
uv pip install --python "$PY" -r requirements.txt

"$PY" -c "import torch; print('  torch', torch.__version__, '| Apple GPU (MPS):', torch.backends.mps.is_available())"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo
  echo "NOTE: ffmpeg not found. WAV/FLAC/MP3 still work, but for M4A or video"
  echo "      files install it with:  brew install ffmpeg"
fi

echo
echo "Setup complete. Double-click run.command to start ShinyAudio."
read -r -p "Press Enter to close..."
