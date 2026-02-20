
import os
import sys
from pipeline.frame_extractor import reconstruct_video

def main():
    processed_dir = "processed_frames"
    output_path = "Bread_Preview.mp4"
    fps = 24.0 # From logs
    
    if not os.path.isdir(processed_dir):
        print(f"Error: {processed_dir} not found.")
        return

    frame_paths = sorted([
        os.path.join(processed_dir, f) 
        for f in os.listdir(processed_dir) 
        if f.endswith(".jpg")
    ])

    if not frame_paths:
        print("Error: No processed frames found.")
        return

    print(f"Reconstructing video from frames in {processed_dir} at {fps} fps...")
    reconstruct_video(processed_dir, output_path, fps, (1280, 720))
    print(f"Preview saved to: {output_path}")

if __name__ == "__main__":
    main()
