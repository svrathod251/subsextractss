"""
synchronizer.py
Converts a per-sampled-frame stream of OCR text into a clean list of
subtitle segments: merges consecutive frames with the same (or near-
duplicate) text into one timed segment, refines the boundary to the
frame where the text actually appeared/disappeared, drops blanks and
low-confidence noise, clamps segment durations to sane bounds, and
resolves any accidental overlaps.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from utils import clean_ocr_text, is_blank, text_similarity, get_logger

logger = get_logger("synchronizer")


@dataclass
class FrameOCR:
    timestamp: float
    text: str
    confidence: float


@dataclass
class SubtitleSegment:
    start: float
    end: float
    text: str
    confidence: float = 1.0


def build_segments(
    frame_results: List[FrameOCR],
    language_code: str = "en",
    confidence_threshold: float = 0.6,
    similarity_threshold: float = 0.85,
    min_duration: float = 0.5,
    max_duration: float = 7.0,
    frame_gap_tolerance: float = 1.0,
) -> List[SubtitleSegment]:
    """
    frame_results must be sorted by timestamp ascending, one entry per
    sampled frame (already OCR'd and averaged to one line of text).
    """
    segments: List[SubtitleSegment] = []
    current_text: Optional[str] = None
    current_start: Optional[float] = None
    current_end: Optional[float] = None
    current_confs: List[float] = []

    def flush():
        nonlocal current_text, current_start, current_end, current_confs
        if current_text is not None and current_start is not None:
            avg_conf = sum(current_confs) / len(current_confs) if current_confs else 0.0
            segments.append(SubtitleSegment(
                start=current_start, end=current_end, text=current_text, confidence=avg_conf,
            ))
        current_text, current_start, current_end, current_confs = None, None, None, []

    for fr in frame_results:
        cleaned = clean_ocr_text(fr.text, language_code)

        if fr.confidence < confidence_threshold or is_blank(cleaned):
            # Gap: end whatever segment is open, unless the gap is short
            # enough to be a flicker (missed detection on one sampled frame).
            if current_end is not None and (fr.timestamp - current_end) <= frame_gap_tolerance:
                continue  # treat as a flicker, keep the segment open
            flush()
            continue

        if current_text is None:
            current_text = cleaned
            current_start = fr.timestamp
            current_end = fr.timestamp
            current_confs = [fr.confidence]
            continue

        same_gap = (fr.timestamp - current_end) <= frame_gap_tolerance
        similar_enough = text_similarity(cleaned, current_text) >= similarity_threshold

        if same_gap and similar_enough:
            current_end = fr.timestamp
            current_confs.append(fr.confidence)
        else:
            flush()
            current_text = cleaned
            current_start = fr.timestamp
            current_end = fr.timestamp
            current_confs = [fr.confidence]

    flush()

    segments = _enforce_durations(segments, min_duration, max_duration)
    segments = _resolve_overlaps(segments)
    logger.info("Synchronizer produced %d subtitle segments", len(segments))
    return segments


def _enforce_durations(segments: List[SubtitleSegment], min_duration: float,
                        max_duration: float) -> List[SubtitleSegment]:
    result = []
    for seg in segments:
        duration = seg.end - seg.start
        if duration <= 0:
            seg.end = seg.start + min_duration
        elif duration < min_duration:
            seg.end = seg.start + min_duration
        elif duration > max_duration:
            seg.end = seg.start + max_duration
        result.append(seg)
    return result


def _resolve_overlaps(segments: List[SubtitleSegment]) -> List[SubtitleSegment]:
    for i in range(len(segments) - 1):
        if segments[i].end > segments[i + 1].start:
            segments[i].end = max(segments[i].start + 0.1, segments[i + 1].start - 0.01)
    return segments


def merge_duplicate_adjacent(segments: List[SubtitleSegment],
                              similarity_threshold: float = 0.9,
                              max_gap: float = 0.5) -> List[SubtitleSegment]:
    """Second pass: merge segments split by a brief false gap that still
    ended up with near-identical text (e.g. a single dropped frame)."""
    if not segments:
        return segments
    merged = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if (seg.start - prev.end) <= max_gap and text_similarity(seg.text, prev.text) >= similarity_threshold:
            prev.end = seg.end
            prev.confidence = (prev.confidence + seg.confidence) / 2
        else:
            merged.append(seg)
    return merged


def to_editor_rows(segments: List[SubtitleSegment]) -> List[dict]:
    return [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
