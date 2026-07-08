#!/usr/bin/env bash
# Launches Hardcoded Subtitle Extractor Pro's Gradio UI.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -d "venv" ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate
else
    echo "[!!] No venv found — did you run ./install.sh first?"
fi

export PORT="${PORT:-7860}"
echo "Starting on http://0.0.0.0:${PORT}"
python3 app.py
