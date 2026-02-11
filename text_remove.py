import os, cv2, json
import easyocr
import numpy as np

# ---------------- CONFIG ----------------
input_dir = "frames"
output_dir = "processed_frames"
meta_dir = "metadata"
verify_dir = "verification"

os.makedirs(output_dir, exist_ok=True)
os.makedirs(meta_dir, exist_ok=True)
os.makedirs(verify_dir, exist_ok=True)

# OCR runs only every N frames (keyframes)
KEYFRAME_EVERY = 10

# Filters
MIN_CONF = 0.55
MIN_W, MIN_H = 15, 10          # ignore tiny text boxes
PADDING = 3                    # expand boxes a little for better removal

# Inpainting
INPAINT_RADIUS = 3
INPAINT_METHOD = cv2.INPAINT_TELEA  # or cv2.INPAINT_NS

# ----------------------------------------

def box_to_xyxy(box):
    # EasyOCR gives 4 points: [top-left, top-right, bottom-right, bottom-left]
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))
    return x1, y1, x2, y2

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def apply_padding(x1, y1, x2, y2, w, h, pad):
    x1 = clamp(x1 - pad, 0, w - 1)
    y1 = clamp(y1 - pad, 0, h - 1)
    x2 = clamp(x2 + pad, 0, w - 1)
    y2 = clamp(y2 + pad, 0, h - 1)
    return x1, y1, x2, y2

def inpaint_text(img, boxes_xyxy):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for (x1, y1, x2, y2) in boxes_xyxy:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)

    # Optional: soften mask edges a bit (helps reduce artifacts)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    out = cv2.inpaint(img, mask, INPAINT_RADIUS, INPAINT_METHOD)
    return out, mask

def draw_boxes(img, boxes_xyxy):
    vis = img.copy()
    for (x1, y1, x2, y2) in boxes_xyxy:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return vis

# ---------------- MAIN ----------------
files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
if not files:
    raise SystemExit("No frames found in 'frames/'")

reader = easyocr.Reader(['en'], gpu=True)  # if GPU works; else set gpu=False

all_metadata = {}
last_boxes = []  # reused on non-keyframes

for idx, file in enumerate(files):
    img_path = os.path.join(input_dir, file)
    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w = img.shape[:2]
    is_keyframe = (idx % KEYFRAME_EVERY == 0)

    boxes_xyxy = []

    if is_keyframe:
        # OCR only on keyframes
        results = reader.readtext(img)

        for box, text, conf in results:
            if conf < MIN_CONF:
                continue

            x1, y1, x2, y2 = box_to_xyxy(box)
            bw, bh = (x2 - x1), (y2 - y1)

            if bw < MIN_W or bh < MIN_H:
                continue

            x1, y1, x2, y2 = apply_padding(x1, y1, x2, y2, w, h, PADDING)
            boxes_xyxy.append((x1, y1, x2, y2))

        last_boxes = boxes_xyxy[:]  # save for reuse
    else:
        # FAST baseline tracking:
        # reuse boxes from last keyframe (simple + surprisingly effective for stable overlays)
        boxes_xyxy = last_boxes[:]

    # Inpaint to remove text
    cleaned, mask = inpaint_text(img, boxes_xyxy)

    # Save cleaned frame
    cv2.imwrite(os.path.join(output_dir, file), cleaned)

    # Save metadata
    all_metadata[file] = {
        "frame_index": idx,
        "keyframe": is_keyframe,
        "boxes_xyxy": boxes_xyxy
    }

    # Save some verification samples
    if idx % (KEYFRAME_EVERY * 5) == 0:
        before_vis = draw_boxes(img, boxes_xyxy)
        after_vis = cleaned.copy()
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        side_by_side = np.hstack([before_vis, mask_vis, after_vis])
        cv2.imwrite(os.path.join(verify_dir, f"verify_{idx:05d}.jpg"), side_by_side)

# Write metadata JSON
meta_path = os.path.join(meta_dir, "text_boxes.json")
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(all_metadata, f, indent=2)

print("Done ✅")
print(f"Cleaned frames: {output_dir}/")
print(f"Metadata: {meta_path}")
print(f"Verification samples: {verify_dir}/")
