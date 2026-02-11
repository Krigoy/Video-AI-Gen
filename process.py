import cv2
import os

input_dir = "frames"
output_dir = "processed_frames"

os.makedirs(output_dir, exist_ok=True)

files = sorted(os.listdir(input_dir))

for file in files:
    img = cv2.imread(os.path.join(input_dir, file))

    if img is None:
        continue

    # 🔴 EXAMPLE CHANGE (visible)
    h, w, _ = img.shape
    cv2.rectangle(img, (100, 100), (400, 300), (0, 0, 255), 4)

    cv2.imwrite(os.path.join(output_dir, file), img)

print("Frames processed")



