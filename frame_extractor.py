"""
frame_extractor.py
Samples frames from a video at a configurable rate (1-30 fps) using
OpenCV. Sampling at less than the source fps is what keeps a 10-minute
1080p video tractable on CPU (per the PRD's performance goals).
"""

import os
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

from utils import get_logger

logger = get_logger("frame_extractor")


@dataclass
class Frame:
    index: int          # sequential sample index
    frame_number: int   # frame number in the source video
    timestamp: float     # seconds
    image: "np.ndarray"  # BGR image


class FrameExtractor:
    def __init__(self, filepath: str, sampling_fps: float = 2.0):
        self.filepath = filepath
        self.sampling_fps = max(0.1, sampling_fps)

    def iter_frames(self, cache_dir: Optional[str] = None) -> Iterator[Frame]:
        """Yield sampled frames. If cache_dir is given, each frame is also
        written to disk as a .jpg for debugging / OCR log purposes."""
        import cv2

        cap = cv2.VideoCapture(self.filepath)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for frame extraction: {self.filepath}")

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(source_fps / self.sampling_fps))

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        sample_index = 0
        frame_number = 0
        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break
                if frame_number % step == 0:
                    ok, image = cap.retrieve()
                    if not ok:
                        break
                    timestamp = frame_number / source_fps
                    if cache_dir:
                        out_path = os.path.join(cache_dir, f"frame_{sample_index:06d}.jpg")
                        cv2.imwrite(out_path, image)
                    yield Frame(
                        index=sample_index,
                        frame_number=frame_number,
                        timestamp=timestamp,
                        image=image,
                    )
                    sample_index += 1
                frame_number += 1
        finally:
            cap.release()

        logger.info(
            "Extracted %d sampled frames (step=%d, source_fps=%.2f, total_frames=%d)",
            sample_index, step, source_fps, total_frames,
        )

    def estimated_sample_count(self, duration: float) -> int:
        return max(1, int(duration * self.sampling_fps))
