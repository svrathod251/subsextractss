"""
config.py
Central configuration object for Hardcoded Subtitle Extractor Pro.
Every tunable exposed in the UI lives here so the rest of the codebase
never hardcodes a setting.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Directories referenced throughout the app (created on import if missing)
DOWNLOADS_DIR = os.path.join(BASE_DIR, "downloads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
MODELS_DIR = os.path.join(BASE_DIR, "models")

for _d in (DOWNLOADS_DIR, OUTPUT_DIR, CACHE_DIR, LOGS_DIR, MODELS_DIR):
    os.makedirs(_d, exist_ok=True)

# Language display name -> ISO-ish code used by the OCR backends.
# PaddleOCR, EasyOCR and Tesseract all use slightly different codes,
# so ocr_engine.py remaps this as needed per-backend.
LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr",
    "Tamil": "ta",
    "Telugu": "te",
    "Japanese": "ja",
    "Chinese": "ch",
    "Korean": "ko",
    "Arabic": "ar",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
}

DETECTION_MODES = ["Auto", "Manual", "AI"]
OCR_BACKENDS = ["paddleocr", "easyocr", "tesseract"]
EXPORT_FORMATS = ["srt", "vtt", "txt", "json"]


@dataclass
class AppConfig:
    # --- Source ---
    language: str = "English"
    ocr_backend: str = "paddleocr"

    # --- OCR settings ---
    confidence_threshold: float = 0.60          # 0.50 - 1.00 slider maps here
    sampling_fps: float = 2.0                   # 1 - 30
    detection_mode: str = "Auto"                # Auto / Manual / AI(heuristic)
    manual_crop_box: Optional[Tuple[float, float, float, float]] = None
    # crop box expressed as fractional (left, top, right, bottom) 0..1

    # --- Synchronization ---
    min_subtitle_duration: float = 0.5           # seconds
    max_subtitle_duration: float = 7.0           # seconds
    similarity_merge_threshold: float = 0.85     # ratio 0..1 to merge near-dupe text

    # --- Performance ---
    use_gpu: bool = False

    # --- Export ---
    export_formats: List[str] = field(default_factory=lambda: ["srt"])
    make_zip: bool = False
    write_processing_report: bool = True

    # --- Output ---
    output_dir: str = OUTPUT_DIR
    theme: str = "default"

    def language_code(self) -> str:
        return LANGUAGES.get(self.language, "en")
