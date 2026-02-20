"""
pipeline/object_detector.py
============================
YOLOv8-based object detection module.

Features:
  - Configurable target class filtering (by COCO class name)
  - Forced CPU execution — no GPU dependency
  - Box padding
  - Returns normalized (x1,y1,x2,y2) bounding boxes + class name + confidence
"""

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Lazy import — ultralytics is heavy
_ultralytics = None


def _get_ultralytics():
    global _ultralytics
    if _ultralytics is None:
        try:
            import ultralytics
            _ultralytics = ultralytics
        except ImportError:
            raise ImportError("ultralytics is not installed. Run: pip install ultralytics")
    return _ultralytics


def _apply_padding(
    x1: int, y1: int, x2: int, y2: int,
    img_w: int, img_h: int, pad: int
) -> Tuple[int, int, int, int]:
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_w - 1, x2 + pad)
    y2 = min(img_h - 1, y2 + pad)
    return x1, y1, x2, y2


# ─────────────────────────────────────────────────────────────
# ObjectDetector class
# ─────────────────────────────────────────────────────────────

class ObjectDetector:
    """
    Detects objects in a single image using YOLOv8.

    Usage
    -----
    detector = ObjectDetector(target_classes=["bottle", "cup"])
    detections = detector.detect(img)
    # detections: list of {"box": (x1,y1,x2,y2), "class": str, "conf": float}
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: str = "cpu",
        conf: float = 0.45,
        iou: float = 0.50,
        padding: int = 6,
        target_classes: Optional[List[str]] = None,
    ):
        self.model_path = model_path
        self.device = device          # always "cpu" for safety
        self.conf = conf
        self.iou = iou
        self.padding = padding
        # Normalise target class names to lowercase for matching
        self.target_classes = (
            [c.lower() for c in target_classes] if target_classes else []
        )
        self._model = None

    def _load_model(self):
        """Lazy-load YOLOv8 model."""
        if self._model is None:
            ul = _get_ultralytics()
            logger.info(f"Loading YOLO model '{self.model_path}' on {self.device} …")
            self._model = ul.YOLO(self.model_path)
            logger.info("YOLO model ready.")

    def detect(self, img: np.ndarray) -> List[dict]:
        """
        Run YOLO detection on *img* and return filtered detections.

        Parameters
        ----------
        img : BGR numpy array (H × W × 3)

        Returns
        -------
        List of dicts: {"box": (x1,y1,x2,y2), "class": str, "conf": float}
        """
        self._load_model()

        h, w = img.shape[:2]

        try:
            results = self._model.predict(
                img,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            logger.warning(f"YOLO predict failed: {exc}")
            return []

        detections = []
        if not results or results[0].boxes is None:
            return detections

        boxes_data = results[0].boxes
        class_names = results[0].names  # dict {id: name}

        for i in range(len(boxes_data)):
            cls_id = int(boxes_data.cls[i].item())
            cls_name = class_names.get(cls_id, str(cls_id)).lower()

            # Class filter — skip if not in target list (when list is non-empty)
            if self.target_classes and cls_name not in self.target_classes:
                continue

            conf_val = float(boxes_data.conf[i].item())
            xyxy = boxes_data.xyxy[i].cpu().numpy().astype(int)
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])

            x1, y1, x2, y2 = _apply_padding(x1, y1, x2, y2, w, h, self.padding)

            detections.append({
                "box": (x1, y1, x2, y2),
                "class": cls_name,
                "conf": conf_val,
            })

        return detections
