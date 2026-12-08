#!/bin/bash
# Start ShinyAudio on macOS. Double-click in Finder.
cd "$(dirname "$0")" || exit 1
if [ ! -x env/bin/python ]; then
  echo "Run setup.command first."
  read -r -p "Press Enter to close..."
  exit 1
fi
# let ops that MPS doesn't support yet fall back to CPU instead of crashing
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "Starting ShinyAudio... (first denoise downloads model weights, please wait)"
env/bin/python app.py "$@"
