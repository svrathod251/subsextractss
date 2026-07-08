"""
subtitle_detector.py
Figures out *where* in the frame the burned-in subtitles live, so OCR
only has to look at a small crop instead of the whole frame (much
faster and far fewer false positives).

Three modes, matching the PRD:
  - Manual: the user supplies a fixed fractional crop box.
  - Auto:   fixed-bottom-crop heuristic (fast, works for the vast
            majority of subtitle styles).
  - AI:     a lightweight heuristic ("AI Detection") that scores
            horizontal bands by text-like edge density across a
            sample of frames and picks the best band(s). This is not
            a trained model — there's no bundled deep-learning text
            detector — but it adapts per-video rather than assuming
            bottom placement, which is what the PRD's "AI Detection"
            step is used for. See README for upgrade path (e.g. CRAFT/DB).
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from utils import get_logger

logger = get_logger("subtitle_detector")

BoxFrac = Tuple[float, float, float, float]  # (left, top, right, bottom) as 0..1 fractions


@dataclass
class SubtitleRegion:
    box_frac: BoxFrac
    label: str = "bottom"


def fixed_bottom_crop(height_ratio: float = 0.22) -> SubtitleRegion:
    """Most burned-in subtitles sit in the bottom ~20% of frame."""
    top = 1.0 - height_ratio
    return SubtitleRegion(box_frac=(0.02, top, 0.98, 0.99), label="bottom")


def crop_frame(image: "np.ndarray", box_frac: BoxFrac) -> "np.ndarray":
    h, w = image.shape[:2]
    left, top, right, bottom = box_frac
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    x1, x2 = max(0, min(x1, w - 1)), max(x1 + 1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(y1 + 1, min(y2, h))
    return image[y1:y2, x1:x2]


def _text_like_score(band: "np.ndarray") -> float:
    """Cheap proxy for 'this band probably contains text': high-frequency
    edge density is typical of text glyphs, especially with outline/shadow
    styling common in burned-in subtitles."""
    import cv2

    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
    edges = cv2.Canny(gray, 60, 160)
    return float(np.mean(edges > 0))


def auto_detect_region(sample_frames: List["np.ndarray"], n_bands: int = 8) -> SubtitleRegion:
    """Score horizontal bands (top/middle/bottom thirds subdivided further)
    across a handful of sample frames and pick the band with the highest,
    most *consistent* text-like edge density — text should appear/disappear
    but recur in the same band across many frames, whereas background
    clutter is noisier and less consistent."""
    if not sample_frames:
        return fixed_bottom_crop()

    h, w = sample_frames[0].shape[:2]
    band_height = 1.0 / n_bands
    band_scores = np.zeros(n_bands)

    for image in sample_frames:
        for i in range(n_bands):
            top = i * band_height
            bottom = top + band_height
            band = crop_frame(image, (0.0, top, 1.0, bottom))
            band_scores[i] += _text_like_score(band)

    band_scores /= len(sample_frames)

    # Prefer bottom-half bands when scores are close (subtitles are rarely
    # centered top), by giving a small positional bonus to lower bands.
    positional_bonus = np.linspace(0.0, 0.05, n_bands)
    weighted = band_scores + positional_bonus

    best_band = int(np.argmax(weighted))
    # expand +/- 1 band around the winner for a bit of margin
    top = max(0, best_band - 1) * band_height
    bottom = min(n_bands, best_band + 2) * band_height

    logger.info("Auto-detected subtitle band %d/%d (score=%.4f)",
                best_band, n_bands, band_scores[best_band])
    label = "bottom" if best_band >= n_bands // 2 else "top"
    return SubtitleRegion(box_frac=(0.02, top, 0.98, min(0.99, bottom)), label=label)


def ai_detect_regions(sample_frames: List["np.ndarray"]) -> List[SubtitleRegion]:
    """'AI Detection' mode: same band-scoring heuristic as auto_detect_region,
    but returns *all* bands that score above a threshold, supporting the
    multi-region / karaoke / dual-subtitle cases called out in the PRD.
    """
    if not sample_frames:
        return [fixed_bottom_crop()]

    n_bands = 10
    h, w = sample_frames[0].shape[:2]
    band_height = 1.0 / n_bands
    band_scores = np.zeros(n_bands)

    for image in sample_frames:
        for i in range(n_bands):
            top = i * band_height
            bottom = top + band_height
            band = crop_frame(image, (0.0, top, 1.0, bottom))
            band_scores[i] += _text_like_score(band)
    band_scores /= len(sample_frames)

    threshold = max(band_scores.mean() + band_scores.std(), band_scores.max() * 0.6)
    regions: List[SubtitleRegion] = []
    i = 0
    while i < n_bands:
        if band_scores[i] >= threshold:
            j = i
            while j + 1 < n_bands and band_scores[j + 1] >= threshold:
                j += 1
            top = max(0, i - 1) * band_height
            bottom = min(n_bands, j + 2) * band_height
            label = "bottom" if i >= n_bands // 2 else ("top" if i < n_bands // 3 else "middle")
            regions.append(SubtitleRegion(box_frac=(0.02, top, 0.98, min(0.99, bottom)), label=label))
            i = j + 1
        else:
            i += 1

    return regions or [fixed_bottom_crop()]


def resolve_regions(mode: str, sample_frames: Optional[List["np.ndarray"]] = None,
                     manual_box: Optional[BoxFrac] = None) -> List[SubtitleRegion]:
    """Single entry point used by app.py to get one-or-more crop regions
    based on the user's chosen Subtitle Detection Mode."""
    if mode == "Manual":
        if not manual_box:
            raise ValueError("Manual mode requires a crop box.")
        return [SubtitleRegion(box_frac=manual_box, label="manual")]
    if mode == "AI":
        return ai_detect_regions(sample_frames or [])
    # default: Auto
    return [auto_detect_region(sample_frames or [])]
