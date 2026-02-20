import json

data = json.load(open('metadata/pipeline_meta.json'))

# Check frames with text detections
for frame_name, frame_data in data.items():
    if frame_data['text_detections']:
        print(f"\n{frame_name}:")
        for detection in frame_data['text_detections']:
            print(f"  Text: '{detection['text']}'")
            print(f"  Box: {detection['box']}")
            print(f"  Conf: {detection['conf']}")
        break  # Just show first frame with text
