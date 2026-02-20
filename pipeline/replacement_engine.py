"""
pipeline/replacement_engine.py
================================
Overlays replacement content (text or image) onto cleaned video frames.

Supported modes:
  - "text"  : render a custom string centred over each detected box
  - "image" : paste a resized overlay image into each detected box
  - "none"  : skip replacement (just return the inpainted frame)

Design decisions:
  - Text rendering: OpenCV putText with optional background rectangle
  - Image blending: uses alpha channel if overlay has 4 channels (BGRA)
  - All operations are CPU-safe

Usage
-----
engine = ReplacementEngine(mode="text", text="REMOVED", text_color=(255,255,255))
final  = engine.apply(cleaned_img, boxes)
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class ReplacementEngine:
    """
    Applies replacement content onto inpainted regions.
    """

    def __init__(
        self,
        mode: str = "none",                      # "text" | "image" | "none"
        # ---- text options ----
        text: str = "",
        target_texts: Optional[List[str]] = None,          # Only replace these specific texts
        text_font_scale: float = 0.7,
        text_thickness: int = 2,
        text_color: Tuple[int, int, int] = (255, 255, 255),   # BGR
        text_bg_color: Optional[Tuple[int, int, int]] = (0, 0, 0),
        text_bg_alpha: float = 0.6,
        # ---- image options ----
        image_path: str = "",
        image_alpha: float = 1.0,
    ):
        self.mode = mode.lower().strip()
        self.text = text
        self.target_texts: List[str] = (
            [t.lower().strip() for t in target_texts]
            if target_texts
            else []
        )
        self.text_font = cv2.FONT_HERSHEY_SIMPLEX
        self.text_font_scale = text_font_scale
        self.text_thickness = text_thickness
        self.text_color = tuple(text_color)
        self.text_bg_color = tuple(text_bg_color) if text_bg_color else None
        self.text_bg_alpha = float(np.clip(text_bg_alpha, 0.0, 1.0))
        self.image_path = image_path
        self.image_alpha = float(np.clip(image_alpha, 0.0, 1.0))

        # Pre-load overlay image if needed
        self._overlay: Optional[np.ndarray] = None
        if self.mode == "image" and image_path:
            self._load_overlay(image_path)

    # ─────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────

    def apply(
        self,
        img: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        text_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> np.ndarray:
        """
        Apply replacement content to img over the given boxes.

        If self.target_texts is provided, only matching text boxes are replaced.
        Otherwise all boxes are replaced.
        """

        if self.mode == "none" or not boxes:
            return img.copy()

        # Normalize Optional → always a list
        text_detections = text_detections or []
        target_list = self.target_texts or []

        result = img.copy()

        for box in boxes:
            should_replace = True

            # If specific target texts are provided → filter strictly
            if target_list:
                should_replace = False  # default: don't replace

                for det in text_detections:
                    det_box = tuple(det.get("box", ()))
                    detected_text = det.get("text", "").lower().strip()

                    if det_box == tuple(box):
                        if any(target in detected_text for target in target_list):
                            should_replace = True
                        break

            if should_replace:
                if self.mode == "text":
                    result = self._apply_text(result, box)
                elif self.mode == "image":
                    result = self._apply_image(result, box)

        return result

    # ─────────────────────────────────────────────────────────
    # Text replacement
    # ─────────────────────────────────────────────────────────

    def _apply_text(
    self, img: np.ndarray, box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Render self.text centred and scaled to fully fit inside box."""

        if not self.text:
            return img

        x1, y1, x2, y2 = box
        box_w = x2 - x1
        box_h = y2 - y1

        if box_w <= 0 or box_h <= 0:
            return img

        font = self.text_font
        thickness = self.text_thickness

        # 🔥 Start big and shrink until it fits
        scale: float = 3.0
        while scale > 0.1:
            (tw, th), baseline = cv2.getTextSize(
                self.text, font, scale, thickness
            )
            if tw <= box_w * 0.9 and th <= box_h * 0.8:
                break
            scale = scale - 0.1

        # Center text
        tx = x1 + (box_w - tw) // 2
        ty = y1 + (box_h + th) // 2

        # 🔥 Background blend over entire box (NOT tiny label box)
        if self.text_bg_color is not None:
            overlay = img.copy()

            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                tuple(self.text_bg_color),
                thickness=cv2.FILLED,
            )

            img = cv2.addWeighted(
                overlay,
                self.text_bg_alpha,
                img,
                1 - self.text_bg_alpha,
                0,
            )

        # Draw text
        cv2.putText(
            img,
            self.text,
            (tx, ty),
            font,
            scale,
            tuple(self.text_color),
            thickness,
            lineType=cv2.LINE_AA,
        )

        return img

    # ─────────────────────────────────────────────────────────
    # Image replacement
    # ─────────────────────────────────────────────────────────

    def _load_overlay(self, path: str) -> None:
        """Load overlay image (BGRA or BGR) from disk safely."""
        if not os.path.isfile(path):
            logger.warning(
                f"Overlay image not found: '{path}'. Falling back to 'none'."
            )
            self.mode = "none"
            self._overlay = None
            return

        # Load into local variable first
        overlay = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if overlay is None:
            logger.warning(
                f"Could not read overlay image: '{path}'. Falling back to 'none'."
            )
            self.mode = "none"
            self._overlay = None
            return

        # Assign only after validation
        self._overlay = overlay

        logger.info(f"Overlay image loaded: {path}  shape={overlay.shape}")

    def _apply_image(
        self, img: np.ndarray, box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Paste (and blend) the pre-loaded overlay image into *box*."""
        if self._overlay is None:
            return img

        x1, y1, x2, y2 = box
        box_w = x2 - x1
        box_h = y2 - y1

        if box_w <= 0 or box_h <= 0:
            return img

        # Resize overlay to box dimensions
        ov = cv2.resize(self._overlay, (box_w, box_h), interpolation=cv2.INTER_AREA)

        roi = img[y1:y2, x1:x2]

        if ov.shape[2] == 4:
            # Has alpha channel — use it for blending
            alpha_mask = (ov[:, :, 3:4] / 255.0) * self.image_alpha
            ov_bgr = ov[:, :, :3]
            blended = (alpha_mask * ov_bgr + (1.0 - alpha_mask) * roi).astype(np.uint8)
        else:
            # No alpha — simple weighted blend
            blended = cv2.addWeighted(
                ov, self.image_alpha, roi, 1.0 - self.image_alpha, 0
            )

        img[y1:y2, x1:x2] = blended
        return img
