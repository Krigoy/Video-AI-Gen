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

# Optical flow tracking (Lucas-Kanade)
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

MAX_TRACK_JUMP = 60  # pixels; if corners jump too far, tracking is considered bad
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

    # soften mask edges a bit
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    out = cv2.inpaint(img, mask, INPAINT_RADIUS, INPAINT_METHOD)
    return out, mask


def draw_boxes(img, boxes_xyxy):
    vis = img.copy()
    for (x1, y1, x2, y2) in boxes_xyxy:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return vis


def boxes_to_corners(boxes_xyxy):
    """
    For each box (x1,y1,x2,y2) create 4 corners in a consistent order:
    TL, TR, BR, BL
    Returns Nx1x2 float32 points.
    """
    pts = []
    for (x1, y1, x2, y2) in boxes_xyxy:
        pts.extend([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    if not pts:
        return None
    return np.array(pts, dtype=np.float32).reshape(-1, 1, 2)


def corners_to_boxes(corners, img_w, img_h, pad=PADDING):
    """
    Convert corners back to boxes: every 4 points -> one box.
    """
    boxes = []
    corners = corners.reshape(-1, 2)

    if len(corners) % 4 != 0:
        return boxes

    for i in range(0, len(corners), 4):
        pts = corners[i:i+4]
        xs = pts[:, 0]
        ys = pts[:, 1]
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        x1, y1, x2, y2 = apply_padding(x1, y1, x2, y2, img_w, img_h, pad)
        boxes.append((x1, y1, x2, y2))
    return boxes


def tracking_is_ok(old_pts, new_pts, status):
    """
    Validate tracking:
    - all points tracked (status==1)
    - no huge jump
    """
    if old_pts is None or new_pts is None:
        return False
    if status is None or status.sum() != len(status):
        return False

    old_xy = old_pts.reshape(-1, 2)
    new_xy = new_pts.reshape(-1, 2)
    jumps = np.linalg.norm(new_xy - old_xy, axis=1)

    # if any point jumps too much, consider tracking unstable
    return np.all(jumps < MAX_TRACK_JUMP)


# ---------------- MAIN ----------------
files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))])
if not files:
    raise SystemExit("No frames found in 'frames/'")

reader = easyocr.Reader(['en'], gpu=True)  # if GPU fails set gpu=False

all_metadata = {}

last_boxes = []
prev_gray = None
prev_corners = None  # corners of last_boxes in prev frame

for idx, file in enumerate(files):
    img_path = os.path.join(input_dir, file)
    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    is_keyframe = (idx % KEYFRAME_EVERY == 0)

    boxes_xyxy = []

    if is_keyframe or prev_gray is None:
        # ---------- OCR KEYFRAME ----------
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

        last_boxes = boxes_xyxy[:]
        prev_corners = boxes_to_corners(last_boxes)
        prev_gray = gray

    else:
        # ---------- TRACK BETWEEN KEYFRAMES ----------
        if prev_corners is not None and len(prev_corners) > 0:
            new_corners, status, err = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_corners, None,
                winSize=LK_WIN_SIZE,
                maxLevel=LK_MAX_LEVEL,
                criteria=LK_CRITERIA
            )

            if tracking_is_ok(prev_corners, new_corners, status):
                boxes_xyxy = corners_to_boxes(new_corners, w, h, pad=PADDING)
                last_boxes = boxes_xyxy[:]
                prev_corners = boxes_to_corners(last_boxes)
                prev_gray = gray
            else:
                # Tracking failed -> fallback to last boxes (or you can force OCR here)
                boxes_xyxy = last_boxes[:]
                prev_gray = gray
        else:
            boxes_xyxy = last_boxes[:]
            prev_gray = gray

    # Inpaint to remove text
    cleaned, mask = inpaint_text(img, boxes_xyxy)

    # Save cleaned frame
    cv2.imwrite(os.path.join(output_dir, file), cleaned)

    # Save metadata
    all_metadata[file] = {
        "frame_index": idx,
        "keyframe": bool(is_keyframe),
        "boxes_xyxy": boxes_xyxy
    }

    # Verification samples: Before | Mask | After
    if idx % (KEYFRAME_EVERY * 5) == 0:
        before_vis = draw_boxes(img, boxes_xyxy)
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        side_by_side = np.hstack([before_vis, mask_vis, cleaned])
        cv2.imwrite(os.path.join(verify_dir, f"verify_{idx:05d}.jpg"), side_by_side)

# Write metadata JSON
meta_path = os.path.join(meta_dir, "text_boxes.json")
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(all_metadata, f, indent=2)

print("Done ✅")
print(f"Cleaned frames: {output_dir}/")
print(f"Metadata: {meta_path}")
print(f"Verification samples: {verify_dir}/")
