import json

data = json.load(open('metadata/pipeline_meta.json'))

# Check first few frames with text detections
for frame_name in sorted(data.keys())[:10]:
    frame_data = data[frame_name]
    if frame_data['text_detections']:
        print(f"\n{frame_name}:")
        for detection in frame_data['text_detections']:
            print(f"  Text: '{detection['text']}'")
            print(f"  Box: {detection['box']}")
            print(f"  Conf: {detection['conf']}")
        break
