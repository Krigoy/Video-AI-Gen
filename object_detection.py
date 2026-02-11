import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("Bread.mp4")
if not cap.isOpened():
    raise RuntimeError("Could not open input.mp4. Check path/name.")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    "output_tracking.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        # Add conf threshold and tracking persistence
        results = model.track(
            frame,
            persist=True,
            conf=0.4,   # lower = more detections
            iou=0.5,    # better matching
            verbose=False
        )

        annotated = results[0].plot()

    except Exception as e:
        print("Tracking issue, skipping frame:", e)
        annotated = frame  # fallback: write original frame

    out.write(annotated)


cap.release()
out.release()
print("Done  Saved: output_tracking.mp4")
