#!/usr/bin/env bash
# Hardcoded Subtitle Extractor Pro — one-command installer.
# Works on Google Cloud Shell, Debian/Ubuntu Linux, and macOS (with Homebrew).
# On Windows, use WSL2 and run this script from there, or follow the manual
# steps in README.md.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "== Hardcoded Subtitle Extractor Pro: install =="

# --- 1. Detect / install FFmpeg ---
if command -v ffmpeg >/dev/null 2>&1; then
    echo "[ok] ffmpeg already installed: $(ffmpeg -version | head -n1)"
else
    echo "[..] ffmpeg not found, attempting install"
    if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -y && sudo apt-get install -y ffmpeg
    elif command -v brew >/dev/null 2>&1; then
        brew install ffmpeg
    else
        echo "[!!] Could not auto-install ffmpeg. Please install it manually and re-run."
        exit 1
    fi
fi

# --- 2. Python virtual environment ---
if [ ! -d "venv" ]; then
    echo "[..] creating virtual environment"
    python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

# --- 3. Python dependencies ---
echo "[..] upgrading pip"
pip install --upgrade pip

echo "[..] installing Python dependencies (this can take a while — PaddleOCR pulls in paddlepaddle)"
pip install -r requirements.txt

# --- 4. Pre-fetch OCR models (best effort; PaddleOCR downloads them lazily
#         to ./models on first use if this step is skipped or fails offline) ---
echo "[..] warming up OCR model cache (best effort)"
python3 - <<'PY' || echo "[!!] Model warm-up skipped (no network or backend unavailable) — will download on first use instead."
try:
    from paddleocr import PaddleOCR
    PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    print("[ok] PaddleOCR English model ready")
except Exception as exc:
    raise SystemExit(str(exc))
PY

mkdir -p downloads output cache logs models

echo "== Install complete =="
echo "Run ./start.sh to launch the app."
