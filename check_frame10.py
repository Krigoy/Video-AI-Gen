import json

data = json.load(open('metadata/pipeline_meta.json'))
frame_10 = data['frame_000010.jpg']

print('Frame 10 text detections:')
for detection in frame_10['text_detections']:
    print(f"  Text: '{detection['text']}'")
    print(f"  Box: {detection['box']}")
    print(f"  Conf: {detection['conf']}")
