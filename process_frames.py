import cv2
import os
import easyocr

input_dir = "frames"
output_dir = "processed_frames"

os.makedirs(output_dir, exist_ok=True)

reader = easyocr.Reader(['en'], gpu=True)
  # load OCR model once

files = sorted(os.listdir(input_dir))

for file in files: 
    img_path = os.path.join(input_dir, file)
    img = cv2.imread(img_path)

    if img is None:
        continue

    # OCR on the frame
    results = reader.readtext(img)

    for box, text, confidence in results:
        # box = 4 corner points
        (x1, y1) = box[0]
        (x2, y2) = box[2]

        x1, y1 = int(x1), int(y1)
        x2, y2 = int(x2), int(y2)

        # draw box around detected text
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    cv2.imwrite(os.path.join(output_dir, file), img)

print("OCR frames processed")
