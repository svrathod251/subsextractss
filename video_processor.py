"""
video_processor.py
Reads container/stream metadata, validates the file is playable, and
creates a preview thumbnail. Prefers ffprobe (accurate, fast) and
falls back to OpenCV if ffprobe isn't on PATH.
"""

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

from utils import get_logger

logger = get_logger("video_processor")

SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts"}


class VideoValidationError(Exception):
    def __init__(self, message: str, category: str = "unsupported_codec"):
        super().__init__(message)
        self.category = category


@dataclass
class VideoMetadata:
    filepath: str
    duration: float
    fps: float
    codec: str
    width: int
    height: int
    has_audio: bool = True


def _ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def _read_metadata_ffprobe(filepath: str) -> VideoMetadata:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", filepath,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise VideoValidationError(f"ffprobe failed: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    video_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise VideoValidationError("No video stream found in file.", category="unsupported_codec")

    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)

    rate_str = video_stream.get("avg_frame_rate", "0/1")
    try:
        num, den = rate_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 0.0
    except Exception:
        fps = 0.0

    return VideoMetadata(
        filepath=filepath,
        duration=duration,
        fps=fps or 25.0,
        codec=video_stream.get("codec_name", "unknown"),
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        has_audio=audio_stream is not None,
    )


def _read_metadata_opencv(filepath: str) -> VideoMetadata:
    import cv2

    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        raise VideoValidationError("OpenCV could not open the video file.", category="unsupported_codec")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps else 0.0
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip()
    cap.release()

    return VideoMetadata(
        filepath=filepath, duration=duration, fps=fps,
        codec=codec or "unknown", width=width, height=height,
    )


def validate_file(filepath: str) -> None:
    if not os.path.exists(filepath):
        raise VideoValidationError("File does not exist.", category="not_found")
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            category="unsupported_codec",
        )
    if os.path.getsize(filepath) == 0:
        raise VideoValidationError("File is empty or corrupted.", category="unsupported_codec")


def get_metadata(filepath: str) -> VideoMetadata:
    validate_file(filepath)
    if _ffprobe_available():
        try:
            return _read_metadata_ffprobe(filepath)
        except Exception as exc:
            logger.warning("ffprobe failed (%s), falling back to OpenCV", exc)
    return _read_metadata_opencv(filepath)


def create_thumbnail(filepath: str, out_path: str, timestamp: float = 1.0) -> Optional[str]:
    """Grab a single preview frame using ffmpeg if available, else OpenCV."""
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y", "-ss", str(timestamp), "-i", filepath,
            "-frames:v", "1", "-q:v", "2", out_path,
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=30, check=True)
            return out_path if os.path.exists(out_path) else None
        except Exception as exc:
            logger.warning("ffmpeg thumbnail failed (%s), falling back to OpenCV", exc)

    try:
        import cv2
        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(timestamp * fps))
        ok, frame = cap.read()
        cap.release()
        if ok:
            cv2.imwrite(out_path, frame)
            return out_path
    except Exception as exc:
        logger.error("Thumbnail generation failed entirely: %s", exc)
    return None
