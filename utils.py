"""
utils.py
Small stateless helpers shared across the pipeline: logging setup,
OCR text cleanup, SRT/VTT time formatting, fuzzy-similarity, and
system resource stats used by the "Processing" panel in the UI.
"""

import os
import re
import logging
import difflib
from datetime import timedelta
from logging.handlers import RotatingFileHandler

from config import LOGS_DIR


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str, filename: str = "processing.log") -> logging.Logger:
    """Return a logger that writes to logs/<filename> and stdout."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        os.path.join(LOGS_DIR, filename), maxBytes=2_000_000, backupCount=3
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


# --------------------------------------------------------------------------- #
# Text cleanup ("AI Cleanup" stage — rule based, language-aware where cheap)
# --------------------------------------------------------------------------- #
_MULTI_SPACE = re.compile(r"\s+")
_REPEATED_PUNCT = re.compile(r"([!?.,;:])\1{1,}")
_REPEATED_WORD = re.compile(r"\b(\w+)( \1\b)+", flags=re.IGNORECASE)
_STRAY_PIPE = re.compile(r"[|｜]")
_LEADING_JUNK = re.compile(r"^[\-_~•·`'\"]+")
_TRAILING_JUNK = re.compile(r"[\-_~•·`'\"]+$")


def clean_ocr_text(text: str, language_code: str = "en") -> str:
    """Fix common OCR artifacts: stray punctuation, repeated words/spaces,
    mis-recognized separators, and dangling junk characters.
    """
    if not text:
        return ""

    cleaned = text.strip()
    cleaned = _STRAY_PIPE.sub("I", cleaned)  # common OCR confusion for capital I / l
    cleaned = _MULTI_SPACE.sub(" ", cleaned)
    cleaned = _REPEATED_PUNCT.sub(r"\1", cleaned)
    cleaned = _REPEATED_WORD.sub(r"\1", cleaned)
    cleaned = _LEADING_JUNK.sub("", cleaned)
    cleaned = _TRAILING_JUNK.sub("", cleaned)

    # Normalize spacing around punctuation (space-before-punct is almost
    # always an OCR/segmentation artifact in Latin-script languages).
    if language_code in ("en", "fr", "de", "es"):
        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"([,.;:!?])(?=[^\s\"'])", r"\1 ", cleaned)

    return cleaned.strip()


def text_similarity(a: str, b: str) -> float:
    """Ratio 0..1 of how similar two OCR strings are, used to merge
    consecutive frames that OCR'd to nearly-identical text."""
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_blank(text: str) -> bool:
    stripped = re.sub(r"[\W_]+", "", text or "", flags=re.UNICODE)
    return len(stripped) == 0


# --------------------------------------------------------------------------- #
# Timestamp formatting
# --------------------------------------------------------------------------- #
def seconds_to_srt_timestamp(seconds: float) -> str:
    td = timedelta(seconds=max(0.0, seconds))
    total_ms = int(td.total_seconds() * 1000)
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def seconds_to_vtt_timestamp(seconds: float) -> str:
    return seconds_to_srt_timestamp(seconds).replace(",", ".")


# --------------------------------------------------------------------------- #
# System stats (best effort — psutil may be unavailable on some hosts)
# --------------------------------------------------------------------------- #
def get_system_stats() -> dict:
    stats = {"cpu_percent": None, "memory_percent": None, "memory_used_mb": None,
              "gpu_available": False, "gpu_name": None}
    try:
        import psutil
        stats["cpu_percent"] = psutil.cpu_percent(interval=0.1)
        vm = psutil.virtual_memory()
        stats["memory_percent"] = vm.percent
        stats["memory_used_mb"] = round(vm.used / (1024 * 1024), 1)
    except Exception:
        pass

    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=2,
        )
        if result.returncode == 0 and result.stdout.strip():
            stats["gpu_available"] = True
            stats["gpu_name"] = result.stdout.strip().splitlines()[0]
    except Exception:
        pass

    return stats


def format_eta(elapsed_seconds: float, progress_fraction: float) -> float:
    """Simple linear ETA estimate in seconds, given elapsed time and 0..1 progress."""
    if progress_fraction <= 0.0001:
        return 0.0
    total_est = elapsed_seconds / progress_fraction
    return max(0.0, total_est - elapsed_seconds)
