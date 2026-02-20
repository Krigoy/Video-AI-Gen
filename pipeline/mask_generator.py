"""
pipeline/mask_generator.py
===========================
Generates binary inpainting masks from bounding boxes.

A mask is an 8-bit single-channel image where:
  255 = region to inpaint / remove
    0 = background (keep as-is)

Features:
  - Multiple boxes merged into one mask per frame
  - Configurable morphological dilation (enlarges mask slightly)
  - Optional Gaussian blur for feathered edges
"""

import logging
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def generate_mask(
    img_shape: Tuple[int, int],
    boxes: List[Tuple[int, int, int, int]],
    dilation_iterations: int = 2,
    blur_kernel: int = 0,
) -> np.ndarray:
    """
    Build a binary mask from a list of (x1,y1,x2,y2) boxes.

    Parameters
    ----------
    img_shape          : (height, width) of the target frame
    boxes              : list of (x1,y1,x2,y2) regions to mask
    dilation_iterations: number of morphological dilation passes
    blur_kernel        : Gaussian blur kernel size (0 = skip, must be odd)

    Returns
    -------
    mask : np.ndarray  shape (H, W), dtype uint8, values 0 or 255
    """
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for (x1, y1, x2, y2) in boxes:
        # Clamp to image bounds
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        if x2 > x1 and y2 > y1:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=cv2.FILLED)

    # Dilation — expands mask edges to better cover detection boundaries
    if dilation_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=dilation_iterations)

    # Optional blur — creates soft feathered edge
    if blur_kernel > 0:
        k = blur_kernel | 1  # ensure odd
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        # Binarise back after blur
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return mask


def mask_is_empty(mask: np.ndarray) -> bool:
    """Return True if mask has no active (255) pixels."""
    return not bool(mask.any())
