"""
pipeline/metadata_handler.py
=============================
Records per-frame detection and processing metadata, then serialises
everything to a JSON file at the end of the pipeline run.

Schema (per frame entry)
------------------------
{
  "frame_index": int,
  "is_keyframe": bool,
  "text_detections": [{"box": [x1,y1,x2,y2], "text": str, "conf": float}, ...],
  "object_detections": [{"box": [x1,y1,x2,y2], "class": str, "conf": float}, ...],
  "all_boxes": [[x1,y1,x2,y2], ...]
}
"""

import json
import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class MetadataHandler:
    """
    Accumulates per-frame metadata and saves to JSON.

    Usage
    -----
    handler = MetadataHandler("metadata")
    handler.record_frame("frame_000001.jpg", {...})
    handler.save()
    """

    def __init__(self, out_dir: str, filename: str = "pipeline_meta.json"):
        self.out_dir = out_dir
        self.filename = filename
        self._data: Dict[str, Any] = {}

    def record_frame(self, frame_name: str, data: Dict[str, Any]) -> None:
        """
        Store metadata dict for one frame.

        Parameters
        ----------
        frame_name : filename of the frame (e.g. "frame_000042.jpg")
        data       : arbitrary dict — will be stored under *frame_name* key
        """
        self._data[frame_name] = data

    def save(self) -> str:
        """
        Write accumulated metadata to JSON file.

        Returns
        -------
        Absolute path to the written JSON file.
        """
        os.makedirs(self.out_dir, exist_ok=True)
        out_path = os.path.join(self.out_dir, self.filename)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)

        logger.info(f"Metadata saved: '{out_path}'  ({len(self._data)} frames)")
        return out_path

    def frame_count(self) -> int:
        """Return number of frames recorded so far."""
        return len(self._data)

    def get(self, frame_name: str) -> Dict[str, Any]:
        """Retrieve metadata for a specific frame (or empty dict)."""
        return self._data.get(frame_name, {})
