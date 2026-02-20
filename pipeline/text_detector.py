"""
pipeline/text_detector.py
==========================
EasyOCR-based text detection module.

Features:
  - Configurable confidence / size filters
  - Box padding
  - CPU-safe (gpu=False by default)
  - Returns normalized (x1,y1,x2,y2) bounding boxes + text + confidence
"""

import logging
import math
from typing import List, Tuple, Dict

import numpy as np

logger = logging.getLogger(__name__)

# Lazy import to avoid loading EasyOCR until first use
_easyocr = None


def _get_easyocr():
    global _easyocr
    if _easyocr is None:
        try:
            import easyocr
            _easyocr = easyocr
        except ImportError:
            raise ImportError("easyocr is not installed. Run: pip install easyocr")
    return _easyocr


# ─────────────────────────────────────────────────────────────
# Helper geometry
# ─────────────────────────────────────────────────────────────

def _box_to_xyxy(box) -> Tuple[int, int, int, int]:
    """Convert EasyOCR 4-corner polygon → axis-aligned (x1,y1,x2,y2)."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def _apply_padding(
    x1: int, y1: int, x2: int, y2: int,
    img_w: int, img_h: int, pad: int
) -> Tuple[int, int, int, int]:
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_w - 1, x2 + pad)
    y2 = min(img_h - 1, y2 + pad)
    return x1, y1, x2, y2


def merge_neighboring_boxes(detections: List[dict], threshold: int = 60) -> List[dict]:
    """
    Groups detections that are close to each other and merges them into a single box.
    Useful for joining 'Sunlight' and 'Bakery' into one region.
    """
    if len(detections) < 2:
        return detections

    # Sort detections by x coordinate primarily
    sorted_det = sorted(detections, key=lambda x: (x["box"][0], x["box"][1]))
    
    merged = []
    if not sorted_det:
        return []
        
    current = sorted_det[0].copy()
    
    for next_det_orig in sorted_det[1:]:
        next_det = next_det_orig.copy()
        c_x1, c_y1, c_x2, c_y2 = current["box"]
        n_x1, n_y1, n_x2, n_y2 = next_det["box"]
        
        # Geometry checks
        c_h = c_y2 - c_y1
        # Vertical overlap: are they on the same "line"?
        v_overlap = max(0, min(c_y2, n_y2) - max(c_y1, n_y1))
        # Horizontal distance
        h_dist = n_x1 - c_x2
        
        # If overlap is significant (at least 30% of height) and distance is small
        if v_overlap > (c_h * 0.3) and h_dist < threshold:
            # Merge
            new_box = (
                min(c_x1, n_x1),
                min(c_y1, n_y1),
                max(c_x2, n_x2),
                max(c_y2, n_y2)
            )
            current["box"] = new_box
            current["text"] = (current["text"] + " " + next_det["text"]).strip()
            current["conf"] = (current["conf"] + next_det["conf"]) / 2
        else:
            merged.append(current)
            current = next_det
            
    merged.append(current)
    return merged


# ─────────────────────────────────────────────────────────────
# TextDetector class
# ─────────────────────────────────────────────────────────────

class TextDetector:
    """
    Detects text regions in a single image using EasyOCR.

    Usage
    -----
    detector = TextDetector(gpu=False)
    detections = detector.detect(img)
    # detections: list of {"box": (x1,y1,x2,y2), "text": str, "conf": float}
    """

    def __init__(
        self,
        languages: List[str] = None,
        gpu: bool = False,
        min_conf: float = 0.55,
        min_width: int = 15,
        min_height: int = 10,
        padding: int = 4,
    ):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.min_conf = min_conf
        self.min_width = min_width
        self.min_height = min_height
        self.padding = padding
        self._reader = None

    def _load_reader(self):
        """Lazy-load EasyOCR reader (expensive first-time cost)."""
        if self._reader is None:
            easyocr = _get_easyocr()
            logger.info(f"Loading EasyOCR reader  (gpu={self.gpu}, lang={self.languages}) …")
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
            logger.info("EasyOCR reader ready.")

    def detect(self, img: np.ndarray) -> List[dict]:
        """
        Run OCR on *img* and return filtered detections.

        Parameters
        ----------
        img : BGR numpy array (H × W × 3)

        Returns
        -------
        List of dicts: {"box": (x1,y1,x2,y2), "text": str, "conf": float}
        """
        self._load_reader()

        h, w = img.shape[:2]
        raw = self._reader.readtext(img)

        results = []
        for (corners, text, conf) in raw:
            text_str = text.strip()
            if conf < self.min_conf:
                continue

            x1, y1, x2, y2 = _box_to_xyxy(corners)
            bw, bh = x2 - x1, y2 - y1

            if bw < self.min_width or bh < self.min_height:
                continue

            x1, y1, x2, y2 = _apply_padding(x1, y1, x2, y2, w, h, self.padding)

            results.append({
                "box": (x1, y1, x2, y2),
                "text": text_str,
                "conf": float(conf),
            })

        # Merge neighboring words (e.g. "Sunlight" + "Bakery")
        if results:
            results = merge_neighboring_boxes(results)

        return results
