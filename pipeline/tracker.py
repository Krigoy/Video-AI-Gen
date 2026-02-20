"""
pipeline/tracker.py
====================
Lucas-Kanade sparse optical-flow box tracker.

Given bounding boxes detected on a keyframe, this module tracks
those boxes across subsequent frames until the next keyframe,
at which point fresh detections replace the tracked positions.

Design:
  - Each box is represented by its 4 corner points (TL, TR, BR, BL)
  - calcOpticalFlowPyrLK propagates corners frame-to-frame
  - Quality checks: all points must be tracked + no large jumps
  - On failure: fall back to previous valid boxes (configurable)
"""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _boxes_to_corners(boxes: List[Tuple]) -> Optional[np.ndarray]:
    """
    Convert a list of (x1,y1,x2,y2) boxes into an Nx1x2 float32
    point array: 4 corners per box in order TL, TR, BR, BL.
    """
    if not boxes:
        return None
    pts = []
    for (x1, y1, x2, y2) in boxes:
        pts.extend([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    return np.array(pts, dtype=np.float32).reshape(-1, 1, 2)


def _corners_to_boxes(
    corners: np.ndarray,
    img_w: int,
    img_h: int,
    padding: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """
    Reconstruct (x1,y1,x2,y2) boxes from a flat Nx1x2 corners array.
    Every 4 consecutive points form one box.
    """
    pts = corners.reshape(-1, 2)
    if len(pts) % 4 != 0:
        return []

    boxes = []
    for i in range(0, len(pts), 4):
        group = pts[i: i + 4]
        xs, ys = group[:, 0], group[:, 1]
        x1 = max(0, int(xs.min()) - padding)
        y1 = max(0, int(ys.min()) - padding)
        x2 = min(img_w - 1, int(xs.max()) + padding)
        y2 = min(img_h - 1, int(ys.max()) + padding)
        boxes.append((x1, y1, x2, y2))
    return boxes


def _tracking_valid(
    old_pts: Optional[np.ndarray],
    new_pts: Optional[np.ndarray],
    status: Optional[np.ndarray],
    max_jump: float,
) -> bool:
    """
    Return True if all points were successfully tracked
    and none jumped further than *max_jump* pixels.
    """
    if old_pts is None or new_pts is None or status is None:
        return False
    if int(status.sum()) != len(status):
        return False  # at least one point lost

    old_xy = old_pts.reshape(-1, 2)
    new_xy = new_pts.reshape(-1, 2)
    jumps = np.linalg.norm(new_xy - old_xy, axis=1)
    return bool(np.all(jumps < max_jump))


# ─────────────────────────────────────────────────────────────
# LKTracker class
# ─────────────────────────────────────────────────────────────

class LKTracker:
    """
    Lightweight Lucas-Kanade optical flow box tracker.

    Typical usage in the pipeline
    ------------------------------
    tracker = LKTracker()

    For each frame:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if is_keyframe:
            tracked_boxes = fresh_detections          # reset tracker
            tracker.reset(gray, tracked_boxes)
        else:
            tracked_boxes = tracker.update(gray)      # propagate
    """

    def __init__(
        self,
        win_size: Tuple[int, int] = (21, 21),
        max_level: int = 3,
        max_jump_pixels: float = 80.0,
        fallback_to_last: bool = True,
    ):
        self.win_size = tuple(win_size)
        self.max_level = max_level
        self.max_jump = max_jump_pixels
        self.fallback = fallback_to_last

        # LK termination criteria
        self._criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        )

        # Internal state
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_corners: Optional[np.ndarray] = None
        self._last_boxes: List[Tuple] = []
        self._img_w: int = 0
        self._img_h: int = 0

    def reset(
        self,
        gray: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
    ) -> None:
        """
        Set tracker state from fresh keyframe detections.

        Parameters
        ----------
        gray  : grayscale frame (H × W, uint8)
        boxes : list of (x1,y1,x2,y2) bounding boxes from detector
        """
        self._img_h, self._img_w = gray.shape[:2]
        self._prev_gray = gray.copy()
        self._last_boxes = list(boxes)
        self._prev_corners = _boxes_to_corners(boxes)

    def update(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Propagate boxes from the previous frame to *gray*.

        Returns
        -------
        List of tracked (x1,y1,x2,y2) boxes (may be empty if no boxes).
        """
        h, w = gray.shape[:2]

        # Nothing to track
        if self._prev_corners is None or len(self._prev_corners) == 0:
            self._prev_gray = gray.copy()
            return list(self._last_boxes)

        try:
            new_corners, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                self._prev_corners,
                None,
                winSize=self.win_size,
                maxLevel=self.max_level,
                criteria=self._criteria,
            )
        except cv2.error as exc:
            logger.warning(f"Optical flow error: {exc}; using fallback boxes.")
            self._prev_gray = gray.copy()
            return list(self._last_boxes)

        if _tracking_valid(self._prev_corners, new_corners, status, self.max_jump):
            # Tracking succeeded — update state
            boxes = _corners_to_boxes(new_corners, w, h, padding=0)
            self._last_boxes = boxes
            self._prev_corners = _boxes_to_corners(boxes)
            self._prev_gray = gray.copy()
            return boxes
        else:
            # Tracking failed — fall back to last known positions
            logger.debug("Tracking quality insufficient; using last valid boxes.")
            if self.fallback:
                self._prev_gray = gray.copy()
                # Re-anchor corners to last boxes for next frame
                self._prev_corners = _boxes_to_corners(self._last_boxes)
                return list(self._last_boxes)
            else:
                self._prev_gray = gray.copy()
                self._last_boxes = []
                self._prev_corners = None
                return []

    @property
    def has_state(self) -> bool:
        """True if the tracker has been initialised with at least one keyframe."""
        return self._prev_gray is not None
