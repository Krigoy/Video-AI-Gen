"""
pipeline/frame_extractor.py
============================
Handles:
  - Splitting an input video into individual JPEG/PNG frames
  - Reconstructing a video from a directory of processed frames

CPU-safe: uses only OpenCV; no GPU required.
"""

import logging
import os
from pathlib import Path
from typing import List, Tuple, Optional

import cv2

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Frame Extraction
# ─────────────────────────────────────────────────────────────

def extract_frames(
    video_path: str,
    out_dir: str,
    scale: float = 1.0,
    frame_fmt: str = "jpg",
    jpeg_quality: int = 92,
) -> Tuple[List[str], float, Tuple[int, int]]:
    """
    Extract every frame from *video_path* into *out_dir*.

    Parameters
    ----------
    video_path   : path to input video file
    out_dir      : directory where frames are saved
    scale        : resize factor (0 < scale ≤ 1.0) for faster processing
    frame_fmt    : "jpg" or "png"
    jpeg_quality : JPEG quality (ignored for PNG)

    Returns
    -------
    (frame_paths, fps, (width, height))
    frame_paths — sorted list of saved frame paths
    fps         — frames-per-second of the source video
    (w, h)      — frame dimensions AFTER scaling
    """
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Clamp scale
    scale = max(0.1, min(1.0, scale))
    out_w = int(src_w * scale)
    out_h = int(src_h * scale)

    encode_params = []
    ext = frame_fmt.lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        ext = "jpg"
    else:
        ext = "png"

    frame_paths: List[str] = []
    idx = 0

    logger.info(f"Extracting frames from '{video_path}' -> '{out_dir}'  "
                f"(fps={fps:.1f}, {src_w}x{src_h} -> {out_w}x{out_h}, ~{total} frames)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        name = f"frame_{idx:06d}.{ext}"
        save_path = os.path.join(out_dir, name)
        cv2.imwrite(save_path, frame, encode_params)
        frame_paths.append(save_path)
        idx += 1

    cap.release()
    logger.info(f"Extracted {idx} frames.")
    return frame_paths, fps, (out_w, out_h)


# ─────────────────────────────────────────────────────────────
# Video Reconstruction
# ─────────────────────────────────────────────────────────────

def reconstruct_video(
    frame_dir: str,
    output_path: str,
    fps: float,
    size: Tuple[int, int],
    codec: str = "mp4v",
) -> None:
    """
    Stitch all image frames in *frame_dir* (sorted) into an output MP4.

    Parameters
    ----------
    frame_dir   : directory containing processed frame images
    output_path : destination video file path
    fps         : frames per second
    size        : (width, height) of the frames
    codec       : fourcc codec string (default "mp4v")
    """
    files = sorted([
        os.path.join(frame_dir, f)
        for f in os.listdir(frame_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if not files:
        raise RuntimeError(f"No frames found in '{frame_dir}' to reconstruct video.")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, size)

    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed to open '{output_path}'. Check codec/permissions.")

    logger.info(f"Reconstructing video '{output_path}'  ({len(files)} frames, {fps:.1f} fps, {size[0]}x{size[1]})")

    written = 0
    for fpath in files:
        frame = cv2.imread(fpath)
        if frame is None:
            logger.warning(f"  Skipping unreadable frame: {fpath}")
            continue

        # Safety: resize if frame doesn't match expected size
        h, w = frame.shape[:2]
        if (w, h) != size:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

        writer.write(frame)
        written += 1

    writer.release()
    logger.info(f"Video saved: '{output_path}' ({written} frames written).")


def get_video_info(video_path: str) -> dict:
    """
    Return basic metadata about a video file without reading all frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info
