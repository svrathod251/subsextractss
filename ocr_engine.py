"""
ocr_engine.py
Thin, swappable OCR layer. PaddleOCR is the primary framework per the
PRD (multi-language, angle detection, confidence scores, GPU support,
batch OCR). EasyOCR and Tesseract are supported as lighter-weight or
no-GPU-friendly fallbacks, selected automatically if PaddleOCR isn't
installed, or explicitly via config.ocr_backend.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from utils import get_logger

logger = get_logger("ocr_engine")

# Per-backend language code remapping (display language -> backend code)
_PADDLE_LANG = {
    "en": "en", "hi": "hi", "mr": "mr", "ta": "ta", "te": "te",
    "ja": "japan", "ch": "ch", "ko": "korean", "ar": "ar",
    "fr": "fr", "de": "german", "es": "es",
}
_EASYOCR_LANG = {
    "en": "en", "hi": "hi", "mr": "mr", "ta": "ta", "te": "te",
    "ja": "ja", "ch": "ch_sim", "ko": "ko", "ar": "ar",
    "fr": "fr", "de": "de", "es": "es",
}
_TESSERACT_LANG = {
    "en": "eng", "hi": "hin", "mr": "mar", "ta": "tam", "te": "tel",
    "ja": "jpn", "ch": "chi_sim", "ko": "kor", "ar": "ara",
    "fr": "fra", "de": "deu", "es": "spa",
}


@dataclass
class OCRResult:
    text: str
    confidence: float  # 0..1


class OCREngine:
    """Lazily loads the requested backend on first use (model downloads /
    GPU init are expensive, so we don't pay that cost until Process is hit)."""

    def __init__(self, backend: str = "paddleocr", language_code: str = "en", use_gpu: bool = False):
        self.requested_backend = backend
        self.language_code = language_code
        self.use_gpu = use_gpu
        self._backend = None
        self._impl = None

    # ------------------------------------------------------------------ #
    def _init_paddle(self):
        from paddleocr import PaddleOCR
        lang = _PADDLE_LANG.get(self.language_code, "en")
        self._impl = PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=self.use_gpu, show_log=False)
        self._backend = "paddleocr"

    def _init_easyocr(self):
        import easyocr
        lang = _EASYOCR_LANG.get(self.language_code, "en")
        self._impl = easyocr.Reader([lang], gpu=self.use_gpu)
        self._backend = "easyocr"

    def _init_tesseract(self):
        import pytesseract  # noqa: F401  (import check only; called functionally)
        self._impl = pytesseract
        self._backend = "tesseract"

    def _ensure_loaded(self):
        if self._impl is not None:
            return
        order = [self.requested_backend] + [b for b in ("paddleocr", "easyocr", "tesseract")
                                             if b != self.requested_backend]
        last_exc = None
        for backend in order:
            try:
                {"paddleocr": self._init_paddle,
                 "easyocr": self._init_easyocr,
                 "tesseract": self._init_tesseract}[backend]()
                if backend != self.requested_backend:
                    logger.warning("Requested OCR backend '%s' unavailable; using '%s' instead.",
                                   self.requested_backend, backend)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("OCR backend '%s' failed to initialize: %s", backend, exc)
                last_exc = exc
        raise RuntimeError(
            "No OCR backend could be initialized (tried paddleocr, easyocr, tesseract). "
            f"Last error: {last_exc}"
        )

    @property
    def backend(self) -> str:
        self._ensure_loaded()
        return self._backend

    # ------------------------------------------------------------------ #
    def run(self, image: "np.ndarray") -> List[OCRResult]:
        """Run OCR on a single (already cropped) BGR image. Returns one
        OCRResult per detected text line, in reading order."""
        self._ensure_loaded()
        if image is None or image.size == 0:
            return []

        if self._backend == "paddleocr":
            return self._run_paddle(image)
        if self._backend == "easyocr":
            return self._run_easyocr(image)
        return self._run_tesseract(image)

    def run_batch(self, images: List["np.ndarray"]) -> List[List[OCRResult]]:
        return [self.run(img) for img in images]

    # ------------------------------------------------------------------ #
    def _run_paddle(self, image) -> List[OCRResult]:
        raw = self._impl.ocr(image, cls=True)
        results: List[OCRResult] = []
        for line_group in raw or []:
            for line in line_group or []:
                _, (text, conf) = line
                if text:
                    results.append(OCRResult(text=text, confidence=float(conf)))
        return results

    def _run_easyocr(self, image) -> List[OCRResult]:
        raw = self._impl.readtext(image)
        return [OCRResult(text=text, confidence=float(conf)) for (_box, text, conf) in raw if text]

    def _run_tesseract(self, image) -> List[OCRResult]:
        import cv2
        lang = _TESSERACT_LANG.get(self.language_code, "eng")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        data = self._impl.image_to_data(gray, lang=lang, output_type=self._impl.Output.DICT)
        words, confs = [], []
        for i, word in enumerate(data.get("text", [])):
            if word and word.strip():
                words.append(word.strip())
                try:
                    confs.append(max(0.0, float(data["conf"][i])) / 100.0)
                except (ValueError, IndexError):
                    confs.append(0.5)
        if not words:
            return []
        text = " ".join(words)
        confidence = sum(confs) / len(confs) if confs else 0.0
        return [OCRResult(text=text, confidence=confidence)]

    def combined_text(self, results: List[OCRResult]) -> OCRResult:
        """Merge multi-line OCR results from one crop into a single subtitle line."""
        if not results:
            return OCRResult(text="", confidence=0.0)
        text = " ".join(r.text for r in results if r.text).strip()
        avg_conf = sum(r.confidence for r in results) / len(results)
        return OCRResult(text=text, confidence=avg_conf)
