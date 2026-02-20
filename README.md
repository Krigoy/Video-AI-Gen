# AI Video Editor

End-to-end video editing pipeline that detects text and branded objects, removes them via inpainting, and optionally replaces them with custom content.

## Features
- **Text removal** — EasyOCR detects text regions per video
- **Object removal** — YOLOv8n detects configurable object classes
- **Optical flow tracking** — Lucas-Kanade propagates detections across frames (fast, CPU-safe)
- **Inpainting** — OpenCV TELEA/NS fills removed regions seamlessly
- **Replacement** — Overlay custom text or image into cleaned regions
- **CPU-only** — No GPU required; runs on a standard laptop

## Project Structure
```
Video-project-gen-ai-/
├── main.py                     ← Entry point (run this)
├── config.yaml                 ← All parameters
├── requirements.txt
├── pipeline/
│   ├── frame_extractor.py      ← Extract / reconstruct video frames
│   ├── text_detector.py        ← EasyOCR text detection
│   ├── object_detector.py      ← YOLOv8 object detection
│   ├── tracker.py              ← Lucas-Kanade optical flow tracker
│   ├── mask_generator.py       ← Binary mask from bounding boxes
│   ├── inpainter.py            ← cv2.inpaint wrapper
│   ├── replacement_engine.py   ← Text / image overlay
│   └── metadata_handler.py     ← JSON metadata writer
├── frames/                     ← Auto-created: extracted raw frames
├── processed_frames/           ← Auto-created: cleaned frames
├── metadata/                   ← Auto-created: pipeline_meta.json
└── verification/               ← Auto-created: Before|Mask|After debug images
```

## Installation

```bash
pip install -r requirements.txt
```

> **Note**: `ultralytics` (YOLOv8) will download `yolov8n.pt` (~6 MB) automatically on first run.  
> `easyocr` downloads language models (~100 MB) on first run.

## Usage

### Remove text and objects (clean output)
```bash
python main.py --input Cola.mp4
```

### Specify output path
```bash
python main.py --input Cola.mp4 --output cola_cleaned.mp4
```

### Replace removed regions with text
```bash
python main.py --input Bread.mp4 --replace-text "REMOVED"
```

### Replace removed regions with an image
```bash
python main.py --input Bread.mp4 --replace-image logo.png
```

### Target specific object classes
```bash
python main.py --input Cola.mp4 --target-classes bottle cup
```

### Disable object detection (textOnly)
```bash
python main.py --input Cola.mp4 --no-objects
```

### Disable text detection (objects only)
```bash
python main.py --input Cola.mp4 --no-text
```

### Custom config file
```bash
python main.py --input Cola.mp4 --config config.yaml
```

## Output
| File / Folder | Description |
|---|---|
| `output_cleaned.mp4` | Final processed video |
| `metadata/pipeline_meta.json` | Per-frame detection boxes + class labels |
| `verification/verify_XXXXXX.jpg` | Before \| Mask \| After comparison panels |

## Configuration (`config.yaml`)

Key parameters you may want to tune:

| Section | Key | Default | Description |
|---|---|---|---|
| `extraction` | `scale` | `1.0` | Downscale factor (0.5 = half-res, faster) |
| `text_detection` | `keyframe_every` | `10` | OCR runs every N frames |
| `text_detection` | `min_conf` | `0.55` | Minimum OCR confidence |
| `object_detection` | `keyframe_every` | `15` | YOLO runs every N frames |
| `object_detection` | `target_classes` | see yaml | COCO class names to remove |
| `inpainting` | `method` | `telea` | `telea` or `ns` |
| `inpainting` | `radius` | `4` | Inpainting brush radius |

## Performance Tips
- Set `extraction.scale: 0.5` to halve processing resolution (4× faster)
- Increase `text_detection.keyframe_every` to 20–30 for mostly-static text
- Increase `object_detection.keyframe_every` to 30 for slow-moving objects
- Set `object_detection.target_classes: []` to detect/remove ALL objects
