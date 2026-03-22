"""
Video data preprocessing and Dataset class.

Raw data structure:
data/raw/Drone-detection-dataset/Data/
├── Video_V/ ← visible video (.mp4)

Pipeline:
1. preprocess_video() → extracts frames from video, saves .jpg
+ video_metadata.csv
2. VideoDataset → reads frames from disk using CSV metadata

For YOLO training, a separate dataset from Roboflow is used
(images/labels in YOLO format) — train_video.py.
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm


VIDEO_CONFIG = {
    "frame_interval": 0.1,
    "target_size": (416, 416),
    "max_frames": 16,
}


# 1. PREPROCESSING

def _get_label_from_filename(fname: str) -> str:
    """Identify the class (drone / not_drone) by file name"""
    lower = fname.lower()
    if "drone" in lower:
        return "drone"
    elif "heli" in lower:
        return "helicopter"
    elif "bird" in lower:
        return "bird"
    elif "airplane" in lower:
        return "airplane"
    return "background"


def extract_frames_from_video(
    video_path: str,
    output_folder: str,
    frame_rate: int = 15,
    max_frames: int = 200,
) -> int:
    """
    Extract frames from a video file and save as .jpg.

    Args:
        video_path: path to .mp4 file
        output_folder: where to save frames
        frame_rate: save every Nth frame
        max_frames: maximum number of frames

    Returns:
        number of frames saved
    """
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Failed to open video: {video_path}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    print(f"  {video_name} | FPS: {fps} | Frames: {total_frames}")

    frame_count = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_rate == 0:
            frame_path = os.path.join(
                output_folder, f"{video_name}_frame_{saved_count:05d}.jpg"
            )
            cv2.imwrite(frame_path, frame)
            saved_count += 1

            if max_frames and saved_count >= max_frames:
                break

        frame_count += 1

    cap.release()
    return saved_count


def preprocess_video(data_root: str, output_dir: str, config: dict = None) -> pd.DataFrame:
    """
    The main video processing pipeline.

    Extracts frames from Video_V and Video_IR,
    saves .jpg and video_metadata.csv.

    Args:
        data_root: the root of the dataset (Drone-detection-dataset/Data)
        output_dir: where to store the frames and metadata
        config: VIDEO_CONFIG or None

    Returns:
        a DataFrame with metadata
    """
    cfg = config or VIDEO_CONFIG
    frames_dir = os.path.join(output_dir, "video_frames")
    os.makedirs(frames_dir, exist_ok=True)

    records = []

    for modality in ["Video_V", "Video_IR"]:
        modality_path = os.path.join(data_root, modality)
        if not os.path.exists(modality_path):
            print(f"[WARN] Не знайдено: {modality_path}")
            continue

        for fname in tqdm(os.listdir(modality_path), desc=modality):
            if not fname.endswith(".mp4"):
                continue

            label = _get_label_from_filename(fname)
            sample_id = f"{os.path.splitext(fname)[0]}_{modality}"
            sample_dir = os.path.join(frames_dir, sample_id)

            video_path = os.path.join(modality_path, fname)
            saved = extract_frames_from_video(
                video_path, sample_dir,
                frame_rate=15, max_frames=200,
            )

            records.append({
                "sample_id":  sample_id,
                "filename":   fname,
                "frames_dir": sample_dir,
                "num_frames": saved,
                "label":      label,
                "modality":   modality,
            })

    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "video_metadata.csv")
    df.to_csv(csv_path, index=False)

    print(f"\nProcessed {len(df)} video")
    print(df["label"].value_counts().to_string())
    print(f"Saved: {csv_path}")
    return df


# 2. DATASET (for video encoder for fusion)

class VideoDataset(Dataset):
    """
    PyTorch Dataset for video clips.

    Reads frames from disk as video_metadata.csv.
    Splits into train/val/test by unique filename.

    Returns a tensor (max_frames, C, H, W) and a label (binary: drone=1).

    Note: this Dataset is used to train a video encoder
    in the context of fusion, not for standalone YOLO training.
    """

    BINARY_MAP = {
        "drone":      1,
        "helicopter": 0,
        "bird":       0,
        "airplane":   0,
        "background": 0,
    }

    def __init__(
        self,
        metadata_csv: str,
        split: str = "train",
        max_frames: int = 16,
    ):
        """
        Args:
            metadata_csv: path to video_metadata.csv
            split: "train" | "val" | "test"
            max_frames: number of frames per sample
        """
        df = pd.read_csv(metadata_csv)
        self.max_frames = max_frames

        # binary encoding
        df["label_encoded"] = df["label"].map(self.BINARY_MAP)

        # split by unique files
        file_labels = df.groupby("filename")["label"].first().reset_index()

        train_files, temp_files = train_test_split(
            file_labels,
            test_size=0.29,
            stratify=file_labels["label"],
            random_state=42,
        )
        val_files, test_files = train_test_split(
            temp_files,
            test_size=0.55,
            stratify=temp_files["label"],
            random_state=42,
        )

        split_map = {}
        for f in train_files["filename"]: split_map[f] = "train"
        for f in val_files["filename"]: split_map[f] = "val"
        for f in test_files["filename"]: split_map[f] = "test"

        df["split"] = df["filename"].map(split_map)
        self.df = df[df["split"] == split].reset_index(drop=True)

        print(f"  VideoDataset [{split}]: {len(self.df)} video "
              f"із {self.df['filename'].nunique()} files")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        frames_dir = row["frames_dir"]

        # load frames
        frame_files = sorted(
            [f for f in os.listdir(frames_dir) if f.endswith(".jpg")]
        )

        if len(frame_files) > self.max_frames:
            indices = np.linspace(0, len(frame_files) - 1, self.max_frames, dtype=int)
            frame_files = [frame_files[i] for i in indices]

        frames = []
        for fname in frame_files:
            img = cv2.imread(os.path.join(frames_dir, fname))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # normalization [0, 1] and convert to (C, H, W)
            img = torch.FloatTensor(img.astype(np.float32) / 255.0).permute(2, 0, 1)
            frames.append(img)

        # padding with zero frames if less than max_frames
        pad_frame = (frames[0] if frames
                     else torch.zeros(3, *VIDEO_CONFIG["target_size"]))
        while len(frames) < self.max_frames:
            frames.append(torch.zeros_like(pad_frame))

        frames = torch.stack(frames)   # (max_frames, C, H, W)
        label  = int(row["label_encoded"])
        return frames, label


# 3. DATALOADERS

def get_video_dataloaders(
    metadata_csv: str,
    batch_size: int = 8,
    max_frames: int = 16,
    num_workers: int = 2,
) -> tuple:
    """
    Create train / val / test DataLoader-и for video encoder.

    Returns:
        train_loader, val_loader, test_loader
    """
    train_ds = VideoDataset(metadata_csv, split="train", max_frames=max_frames)
    val_ds = VideoDataset(metadata_csv, split="val",   max_frames=max_frames)
    test_ds = VideoDataset(metadata_csv, split="test",  max_frames=max_frames)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader