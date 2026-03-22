"""
Script for building multimodal splits.

Run:
    # With my_final_test_set.csv:
    python src/data/build_splits.py \
        --audio_dir data/raw/Drone-detection-dataset/Data/Audio \
        --video_dir data/raw/Drone-detection-dataset/Data/Video_V \
        --output_dir data/processed/splits \
        --forbidden_csv data/raw/my_final_test_set.csv

    # Or random split:
    python src/data/build_splits.py \
        --audio_dir data/raw/Drone-detection-dataset/Data/Audio \
        --video_dir data/raw/Drone-detection-dataset/Data/Video_V \
        --output_dir data/processed/splits
"""

import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.data.multimodal_dataset import build_splits

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--forbidden_csv", default=None)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()

    build_splits(
        audio_dir=args.audio_dir,
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        forbidden_csv=args.forbidden_csv,
        test_size=args.test_size,
    )