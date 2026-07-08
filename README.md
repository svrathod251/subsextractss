# Hardcoded Subtitle Extractor Pro

Extract burned-in (hardcoded) subtitles from YouTube videos or local video
files, synchronize them into properly timed segments, edit them in-browser,
and export to SRT, WebVTT, TXT, or JSON — all running locally, with no video
or subtitle data sent to any external server.

## Quick start

```bash
git clone <this-repo>   # or unzip the download
cd hardcoded-subtitle-extractor
./install.sh
./start.sh
```

Then open the URL printed in the terminal (default `http://localhost:7860`).

**Windows:** use WSL2 (Ubuntu) and run the same two scripts from there, or
follow the manual steps below directly in PowerShell.

**Google Cloud Shell:** `./install.sh && ./start.sh` works out of the box;
Cloud Shell's web preview can be used to open the app on its forwarded port.

### Manual install (any OS)

```bash
python3 -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
# Ensure ffmpeg is on PATH (brew install ffmpeg / apt-get install ffmpeg / choco install ffmpeg)
python3 app.py
```

## How it works

```
Paste URL / upload file
        ↓
Download (yt-dlp) + read metadata (ffprobe/OpenCV)
        ↓
Sample frames at your chosen FPS (OpenCV)
        ↓
Detect subtitle region (fixed crop / heuristic auto-detect / AI heuristic)
        ↓
OCR each cropped region (PaddleOCR, with EasyOCR/Tesseract fallback)
        ↓
Clean OCR text, merge frames into timed segments, resolve overlaps
        ↓
Review & edit in the built-in subtitle table
        ↓
Export SRT / VTT / TXT / JSON (+ optional ZIP + processing report)
```

## OCR backends

PaddleOCR is the primary engine (multi-language, angle detection, confidence
scores, optional GPU acceleration). If it isn't installed or fails to
initialize on your platform, the app automatically falls back to EasyOCR,
then to Tesseract (`pytesseract` + the `tesseract-ocr` system package) —
whichever is available. You can also force a backend from the OCR Settings
panel.

## Subtitle detection modes

- **Manual** — you specify a fixed crop region.
- **Auto** — scores horizontal bands across a handful of sampled frames for
  text-like edge density and picks the best single band. Works well for the
  common bottom/top subtitle placement.
- **AI** — the same band-scoring approach, but returns *every* band that
  scores above threshold, so it can pick up multiple simultaneous subtitle
  regions (e.g. dual-language, karaoke-style, or non-bottom placements).
  This is a heuristic, not a trained deep-learning text detector — there is
  no bundled neural detection model. If you need robust detection on
  stylized or overlapping-with-scene-text videos, swapping in a model like
  CRAFT or DBNet at `subtitle_detector.py` is the natural upgrade path.

## "Sign in to confirm you're not a bot"

YouTube frequently blocks downloads from cloud/datacenter IP ranges — this
includes **Google Cloud Shell**, most VPS providers, and CI runners — even
though the exact same URL works fine from a home connection. This is a
YouTube-side check, not a bug in this app, and yt-dlp's own maintainers
document it here:
https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp

**Fix: pass cookies from a signed-in browser session.**

1. On a machine where you're signed into YouTube in your browser, export
   cookies in Netscape format:
   - Easiest: install a browser extension like **"Get cookies.txt LOCALLY"**
     (Chrome/Firefox) and export `youtube.com` cookies to a `cookies.txt` file.
   - Or, if `yt-dlp` is installed locally: run
     `yt-dlp --cookies-from-browser chrome --cookies cookies.txt <any-youtube-url>`
     once — this writes `cookies.txt` without needing the extension.
2. In the app's **Extract** tab, open the "YouTube sign-in / cookies"
   section under Video Source and upload that `cookies.txt` file.
3. Click Download again.

If you're running the app **locally** (not Cloud Shell / a remote VM), you
can instead type your browser name (`chrome`, `firefox`, `edge`, `brave`,
`safari`) into "Cookies from browser" and skip the file export — yt-dlp will
read the cookies directly from your browser's local cookie store. This does
**not** work on Cloud Shell/remote environments since your browser isn't
running there.

Treat your exported `cookies.txt` like a password — anyone with it can act
as your logged-in YouTube session. Don't commit it to git or share it.

## Performance notes


Sampling FPS is the main lever for speed: OCR-ing every frame of a 25-30fps
video is rarely necessary since subtitles hold for whole seconds at a time.
2-4 sampling FPS is a good default; raise it only if you're missing
fast-changing (e.g. karaoke) subtitles. GPU acceleration (if `use_gpu` is
enabled and a CUDA-capable GPU + matching paddlepaddle-gpu build is
installed) significantly speeds up OCR on longer videos.

## Project structure

```
hardcoded-subtitle-extractor/
├── app.py                # Gradio UI + pipeline orchestration
├── downloader.py          # yt-dlp wrapper, error classification
├── video_processor.py     # metadata, validation, thumbnails
├── frame_extractor.py     # frame sampling
├── subtitle_detector.py   # region detection (manual/auto/AI heuristic)
├── ocr_engine.py           # PaddleOCR/EasyOCR/Tesseract wrapper
├── synchronizer.py         # frame-OCR → timed subtitle segments
├── subtitle_editor.py      # merge/split/search-replace/validate
├── exporter.py             # SRT/VTT/TXT/JSON + ZIP + report
├── history.py               # local JSON job history
├── config.py                 # AppConfig + constants
├── utils.py                   # logging, text cleanup, time formatting
├── install.sh / start.sh
├── requirements.txt
└── downloads/ output/ cache/ logs/ models/   # runtime data, gitignored
```

## Known limitations / roadmap

These are explicitly deferred (see PRD §25 "Future Enhancements"):
automatic subtitle translation, speaker detection, voice transcription for
videos without hardcoded subtitles, a trained subtitle-style/animation
recognizer, OCR model fine-tuning, a REST API, and mobile/desktop packaging.
The current AI detection mode is a heuristic rather than a trained model —
see the note above.

## Privacy & security

All video download, frame extraction, OCR, and export happens on your own
machine. No telemetry, no third-party tracking, and no video/subtitle
content is uploaded anywhere by this app.
