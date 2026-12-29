"""PPT slide extraction and export module for video briefings."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional

import cv2
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.util import Inches


@dataclass
class ExtractedSlide:
    """Represents a single slide frame extracted from a video."""

    index: int
    timestamp_sec: float
    image_path: str


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS."""
    total = int(seconds)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _frame_difference(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Compute normalized mean absolute difference between two BGR frames."""
    small_a = cv2.resize(cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY), (160, 90))
    small_b = cv2.resize(cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY), (160, 90))
    diff = np.abs(small_a.astype(np.float32) - small_b.astype(np.float32))
    return float(np.mean(diff)) / 255.0


def extract_slides_from_video(
    video_path: str,
    output_dir: str,
    sample_interval_sec: float = 10.0,
    similarity_threshold_pct: float = 95.0,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[ExtractedSlide]:
    """Extract distinct PPT/presentation slide frames from a video file.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory where extracted PNG slides will be saved.
        sample_interval_sec: Interval in seconds between frame checks.
        similarity_threshold_pct: Similarity percentage (0 - 100). If the current
            frame is >= this similar to the previous saved slide, it is skipped.
        progress_callback: Optional callback receiving (percent, message).
        cancel_event: Optional threading.Event to cancel extraction early.

    Returns:
        List of ExtractedSlide objects in chronological order.
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"동영상을 열 수 없습니다: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step_frames = max(1, int(round(fps * sample_interval_sec)))

    slides: List[ExtractedSlide] = []
    last_saved_frame: Optional[np.ndarray] = None
    frame_idx = 0

    try:
        while True:
            if cancel_event and cancel_event.is_set():
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_sec = frame_idx / fps

            if last_saved_frame is None:
                save_slide = True
            else:
                diff = _frame_difference(last_saved_frame, frame)
                similarity_pct = (1.0 - diff) * 100.0
                save_slide = similarity_pct < similarity_threshold_pct

            if save_slide:
                slide_num = len(slides) + 1
                filename = f"slide_{slide_num:03d}.png"
                out_path = os.path.join(output_dir, filename)
                # Use imencode to support non-ASCII (Korean) Windows paths safely
                ok, buf = cv2.imencode(".png", frame)
                if ok:
                    with open(out_path, "wb") as f:
                        f.write(buf.tobytes())
                    slides.append(
                        ExtractedSlide(
                            index=slide_num,
                            timestamp_sec=timestamp_sec,
                            image_path=out_path,
                        )
                    )
                    last_saved_frame = frame.copy()

            if progress_callback and total_frames > 0:
                pct = min(99, int((frame_idx / total_frames) * 100))
                progress_callback(pct, f"슬라이드 추출 중... ({len(slides)}장 감지됨)")

            frame_idx += step_frames
    finally:
        cap.release()

    if progress_callback:
        progress_callback(100, f"슬라이드 추출 완료 (총 {len(slides)}장)")

    return slides


def export_slides_to_pptx(image_paths: List[str], output_pptx_path: str) -> str:
    """Export extracted slide images into a 16:9 PowerPoint (.pptx) file."""
    if not image_paths:
        raise ValueError("내보낼 슬라이드 이미지가 없습니다.")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    for img_path in image_paths:
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.add_picture(
            img_path,
            Inches(0),
            Inches(0),
            width=prs.slide_width,
            height=prs.slide_height,
        )

    prs.save(output_pptx_path)
    return output_pptx_path


def export_slides_to_pdf(image_paths: List[str], output_pdf_path: str) -> str:
    """Export extracted slide images into a single PDF file."""
    if not image_paths:
        raise ValueError("내보낼 슬라이드 이미지가 없습니다.")

    pil_images = [Image.open(p).convert("RGB") for p in image_paths]
    try:
        first, rest = pil_images[0], pil_images[1:]
        first.save(output_pdf_path, save_all=True, append_images=rest)
    finally:
        for img in pil_images:
            img.close()

    return output_pdf_path
