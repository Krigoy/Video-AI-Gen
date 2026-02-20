"""
pipeline/inpainter.py
======================
OpenCV-based image inpainting module.

Supported methods:
  - TELEA (default): Fast marching method — best for text removal
  - NS: Navier-Stokes based — smoother for natural textures

CPU-safe: cv2.inpaint is purely CPU-based.
"""

import logging
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Map config string → OpenCV constant
_METHOD_MAP = {
    "telea": cv2.INPAINT_TELEA,
    "ns": cv2.INPAINT_NS,
}


class Inpainter:
    """
    Thin wrapper around cv2.inpaint.

    Usage
    -----
    inpainter = Inpainter(method="telea", radius=4)
    cleaned   = inpainter.inpaint(img, mask)
    """

    def __init__(self, method: str = "telea", radius: int = 4):
        method_key = method.lower().strip()
        if method_key not in _METHOD_MAP:
            logger.warning(
                f"Unknown inpainting method '{method}'. Defaulting to 'telea'."
            )
            method_key = "telea"
        self.method = _METHOD_MAP[method_key]
        self.method_name = method_key
        self.radius = max(1, radius)

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Inpaint masked regions in *img*.

        Parameters
        ----------
        img  : BGR image (H × W × 3, uint8)
        mask : binary mask (H × W, uint8) — 255 = inpaint region

        Returns
        -------
        Inpainted BGR image (same shape and dtype as *img*)
        """
        if img is None or mask is None:
            raise ValueError("img and mask must not be None")

        if img.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"img shape {img.shape[:2]} != mask shape {mask.shape[:2]}"
            )

        # If mask is empty, skip inpainting (saves CPU time)
        if not mask.any():
            return img.copy()

        # Ensure mask is binary uint8
        mask_bin = (mask > 0).astype(np.uint8) * 255

        result = cv2.inpaint(img, mask_bin, self.radius, self.method)
        return result
