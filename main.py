

import argparse
import logging
import os
import shutil
import sys
import time
from typing import List, Tuple, Optional, Any, cast

import cv2
import numpy as np
import yaml
import io
# ── Pipeline modules ─────────────────────────────────────────
from pipeline.frame_extractor import extract_frames, reconstruct_video
from pipeline.text_detector import TextDetector
from pipeline.object_detector import ObjectDetector
from pipeline.tracker import LKTracker
from pipeline.mask_generator import generate_mask
from pipeline.inpainter import Inpainter
from pipeline.replacement_engine import ReplacementEngine
from pipeline.metadata_handler import MetadataHandler

# ─────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────
stdout = sys.stdout

if isinstance(stdout, io.TextIOWrapper):
    try:
        cast(io.TextIOWrapper, stdout).reconfigure(
            encoding="utf-8",
            errors="replace"
        )
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        logger.warning(f"Config not found: '{config_path}'. Using defaults.")
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cfg_get(cfg: dict, *keys: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in keys:
        if not isinstance(node, dict):
            return default
        node = node.get(k)
        if node is None:
            return default
    return node


# ─────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace, cfg: dict) -> None:
    t_start = time.time()

    if not os.path.isfile(args.input):
        logger.error(f"Input video not found: '{args.input}'")
        sys.exit(1)

    output_path = args.output or "output_cleaned.mp4"

    frames_dir = "frames"
    processed_dir = "processed_frames"
    meta_dir = "metadata"
    verify_dir = "verification"

    # Clean directories
    for d in [frames_dir, processed_dir, meta_dir, verify_dir]:
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    # ── Stage 1: Extract Frames ─────────────────────────────
    frame_paths, fps, frame_size = extract_frames(
        video_path=args.input,
        out_dir=frames_dir,
        scale=1.0,
        frame_fmt="jpg",
        jpeg_quality=92,
    )

    if not frame_paths:
        logger.error("No frames extracted.")
        sys.exit(1)

    # ── Build components ────────────────────────────────────

    text_detector: Optional[TextDetector]=None

    if not args.no_text:
        try:
            text_detector = TextDetector()
        except Exception as e:
            logger.error(f"CRITICAL: Failed to initialize TextDetector. Text detection will be disabled. Error: {e}", exc_info=True)
            text_detector = None

    obj_detector: Optional[ObjectDetector]=None

    if not args.no_objects:
        try:
            obj_detector = ObjectDetector(device="cpu")
        except Exception as e:
            logger.error(f"CRITICAL: Failed to initialize ObjectDetector. Object detection will be disabled. Error: {e}", exc_info=True)
            obj_detector = None

    text_tracker = LKTracker()
    obj_tracker = LKTracker()

    inpainter = Inpainter()

    replacer = ReplacementEngine(
        mode="text" if args.replace_text else ("image" if args.replace_image else "none"),
        text=args.replace_text,
        target_texts=args.target_texts,
        image_path=args.replace_image,
    )

    meta_handler = MetadataHandler(out_dir=meta_dir)

    # ── Stage 2: Frame Processing ───────────────────────────
    text_key_freq = cfg_get(cfg, "text_detection", "keyframe_every", default=10)
    obj_key_freq = cfg_get(cfg, "object_detection", "keyframe_every", default=15)

    last_text_detections: List[dict] = []
    last_obj_detections: List[dict] = []

    for idx, fpath in enumerate(frame_paths):

        img = cv2.imread(fpath)
        if img is None:
            continue

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fname = os.path.basename(fpath)

        # ---- TEXT DETECTION & TRACKING ----
        text_boxes: List[Tuple[int, int, int, int]] = []
        text_detections: List[dict] = []

        if text_detector:
            is_text_keyframe = (idx % text_key_freq == 0)
            
            if is_text_keyframe:
                try:
                    # Defensive double-check before calling detect
                    if text_detector is not None:
                        raw = text_detector.detect(img)
                        text_detections = raw or []
                        text_boxes = [d["box"] for d in text_detections]
                        text_tracker.reset(gray, text_boxes)
                        last_text_detections = text_detections
                    else:
                        logger.error(f"text_detector unexpectedly became None at frame {idx}")
                        text_detections = []
                        text_boxes = []
                except Exception as e:
                    logger.error(f"Text detection failed at frame {idx}: {e}", exc_info=True)
                    text_detections = []
                    text_boxes = []
            else:
                # Track existing boxes
                text_boxes = text_tracker.update(gray)
                # Reuse previous labels/confidence for the tracked boxes
                text_detections = last_text_detections

        # ---- OBJECT DETECTION & TRACKING ----
        obj_boxes: List[Tuple[int, int, int, int]] = []
        obj_detections: List[dict] = []

        if obj_detector:
            is_obj_keyframe = (idx % obj_key_freq == 0)
            
            if is_obj_keyframe:
                try:
                    # Defensive double-check before calling detect
                    if obj_detector is not None:
                        raw = obj_detector.detect(img)
                        obj_detections = raw or []
                        obj_boxes = [d["box"] for d in obj_detections]
                        obj_tracker.reset(gray, obj_boxes)
                        last_obj_detections = obj_detections
                    else:
                        logger.error(f"obj_detector unexpectedly became None at frame {idx}")
                        obj_detections = []
                        obj_boxes = []
                except Exception as e:
                    logger.error(f"Object detection failed at frame {idx}: {e}", exc_info=True)
                    obj_detections = []
                    obj_boxes = []
            else:
                # Track existing boxes
                obj_boxes = obj_tracker.update(gray)
                obj_detections = last_obj_detections

        # ---- MASK (merge both) ----
        all_boxes = text_boxes + obj_boxes

        mask = generate_mask(
            img_shape=(h, w),
            boxes=all_boxes,
            dilation_iterations=cfg_get(cfg, "mask", "dilation_iterations", default=2),
            blur_kernel=cfg_get(cfg, "mask", "blur_kernel", default=0),
        )

        cleaned = inpainter.inpaint(img, mask)

        # ── CORRECT REPLACEMENT LOGIC ───────────────────────
        final = cleaned.copy()

        if replacer.mode == "text":
            final = replacer.apply(
                final,
                text_boxes,
                text_detections,
            )

        elif replacer.mode == "image":
            final = replacer.apply(
                final,
                obj_boxes,
                obj_detections,
            )

        # ---- Save processed frame ----
        out_path = os.path.join(processed_dir, fname)
        cv2.imwrite(out_path, final)

        # ---- Metadata ----
        meta_handler.record_frame(fname, {
            "frame_index": idx,
            "text_detections": text_detections,
            "object_detections": obj_detections,
        })

        if idx % 50 == 0:
            logger.info(f"Processed frame {idx}/{len(frame_paths)}")

    # ── Stage 3: Reconstruct Video ──────────────────────────
    reconstruct_video(
        frame_dir=processed_dir,
        output_path=output_path,
        fps=fps,
        size=frame_size,
        codec="mp4v",
    )

    meta_handler.save()

    logger.info("Pipeline complete.")
    logger.info(f"Output: {output_path}")
    logger.info(f"Total time: {time.time() - t_start:.1f}s")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True)
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--replace-text", default="")
    parser.add_argument("--replace-image", default="")
    parser.add_argument("--target-texts", nargs="*", default=None)
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--no-objects", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config("config.yaml")
    run_pipeline(args, cfg)