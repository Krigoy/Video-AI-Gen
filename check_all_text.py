import json

data = json.load(open('metadata/pipeline_meta.json'))

# Show all unique text detected in the video
unique_texts = set()
for frame_data in data.values():
    for detection in frame_data['text_detections']:
        unique_texts.add(detection['text'])

print("All unique text detected in video:")
for text in sorted(unique_texts):
    print(f"  '{text}'")

print(f"\nTotal unique text strings: {len(unique_texts)}")
