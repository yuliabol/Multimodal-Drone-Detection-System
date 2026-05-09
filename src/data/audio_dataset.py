"""
Audio data preprocessing and Dataset class.

Raw data structure:
data/raw/
├── Drone-detection-dataset/Data/Audio/ ← drone + helicopter + bird + background .wav
└── DroneAudioDataset/Binary_Drone_Audio/yes_drone/ ← additional drone .wav
└── UrbanSound8K/UrbanSound8K.csv ← additional urban sound .wav

Pipeline:
1. preprocess_audio() → reads .wav, cuts into 1-sec segments,
extracts MFCC, stores .npy + audio_metadata.csv
2. AudioDataset → reads .npy from disk with metadata CSV
"""

import os
import shutil
import random
import numpy as np
import pandas as pd
import librosa
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm


AUDIO_CONFIG = {
    "target_sr": 22050,
    "segment_duration": 1.0,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 90,
    "n_mfcc": 40,
    "n_frames": 44,
}

# --- AUGMENTATION CLASSES ---

class SpecAugment:
    """
    SpecAugment — аугментація безпосередньо на MFCC тензорі.
    Маскує випадкові частотні смуги і часові кроки.
    """
    def __init__(self, freq_mask_param=8, time_mask_param=10, num_masks=2):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_masks = num_masks
    
    def __call__(self, mfcc):
        # mfcc shape: (1, freq, time)
        _, freq_dim, time_dim = mfcc.shape
        mfcc_aug = mfcc.clone()
        
        for _ in range(self.num_masks):
            # Frequency masking
            f = np.random.randint(0, self.freq_mask_param)
            f0 = np.random.randint(0, freq_dim - f)
            mfcc_aug[:, f0:f0+f, :] = 0
            
            # Time masking
            t = np.random.randint(0, self.time_mask_param)
            t0 = np.random.randint(0, time_dim - t)
            mfcc_aug[:, :, t0:t0+t] = 0
        
        return mfcc_aug

NOT_DRONE_KEYWORDS = [
    "background", "heli", "bird", "airplane",
    "air_conditioner", "drilling", "engine_idling", "jackhammer",
]


# 1. PREPROCESSING

def _get_label_from_filename(fname: str) -> str:
    """Identify the class (drone / not_drone) by file name"""
    lower = fname.lower()
    for kw in NOT_DRONE_KEYWORDS:
        if kw in lower:
            return "not_drone"
    return "drone"


def copy_drone_audio_dataset(repo_dir: str, audio_dir: str, limit: int = 1000) -> None:
    """
    Copy files from DroneAudioDataset (GitHub) to audio_dir folder.

    Args:
        repo_dir: path to cloned DroneAudioDataset
        audio_dir: target folder (data/raw/.../Audio)
        limit: maximum number of files
    """
    yes_dir = os.path.join(repo_dir, "Binary_Drone_Audio", "yes_drone")
    if not os.path.isdir(yes_dir):
        raise RuntimeError(f"Not found: {yes_dir}")

    all_files = [f for f in os.listdir(yes_dir) if f.lower().endswith(".wav")]
    selected = random.sample(all_files, min(limit, len(all_files)))
    os.makedirs(audio_dir, exist_ok=True)

    for fname in tqdm(selected, desc="Copy drone files"):
        shutil.copy(
            os.path.join(yes_dir, fname),
            os.path.join(audio_dir, f"github_drone_{fname}"),
        )
    print(f"Copied {len(selected)} drone files → {audio_dir}")


def preprocess_audio(data_root: str, output_dir: str, config: dict = None) -> pd.DataFrame:
    """
    The main audio processing pipeline.

    Reads .wav files from data_root/Audio/,
    slices into 1-second segments with augmentation,
    extracts MFCC (40×44), saves as .npy.

    Args:
        data_root: the root of the dataset (Drone-detection-dataset/Data)
        output_dir: where to save the .npy and CSV metadata
        config: AUDIO_CONFIG or None (default is used)

    Returns:
        DataFrame with metadata (segment_id, filename, feature_path, label)
    """
    cfg = config or AUDIO_CONFIG
    audio_dir = os.path.join(data_root, "Audio")
    output_dir = os.path.join(output_dir, "audio_features")
    os.makedirs(output_dir, exist_ok=True)

    records = []
    segment_len = int(cfg["segment_duration"] * cfg["target_sr"])

    for fname in tqdm(os.listdir(audio_dir), desc="Audio processing"):
        if not fname.endswith(".wav"):
            continue

        label = _get_label_from_filename(fname)
        audio_path = os.path.join(audio_dir, fname)

        try:
            y, _ = librosa.load(audio_path, sr=cfg["target_sr"])
        except Exception as e:
            print(f"[WARN] {fname}: {e}")
            continue

        for seg_idx in range(0, len(y), segment_len):
            segment = y[seg_idx : seg_idx + segment_len]

            if len(segment) < segment_len // 2:
                continue

            if len(segment) < segment_len:
                segment = np.pad(segment, (0, segment_len - len(segment)))

            # augmentation
            if np.random.rand() < 0.3:
                rate = np.random.uniform(0.9, 1.1)
                segment = librosa.effects.time_stretch(
                    y=segment.astype(np.float32), rate=rate
                )
            if np.random.rand() < 0.3:
                n_steps = np.random.randint(-2, 3)
                segment = librosa.effects.pitch_shift(
                    y=segment, sr=cfg["target_sr"], n_steps=n_steps
                )
            if np.random.rand() < 0.3:
                segment = segment + 0.005 * np.random.randn(len(segment))

            # MFCC
            mfcc = librosa.feature.mfcc(
                y=segment,
                sr=cfg["target_sr"],
                n_mfcc=cfg["n_mfcc"],
                n_fft=cfg["n_fft"],
                hop_length=cfg["hop_length"],
            )

            if mfcc.shape[1] < cfg["n_frames"]:
                mfcc = np.pad(mfcc, ((0, 0), (0, cfg["n_frames"] - mfcc.shape[1])))
            else:
                mfcc = mfcc[:, : cfg["n_frames"]]

            seg_id = f"{fname.split('.')[0]}_seg{seg_idx // segment_len}"
            save_path = os.path.join(output_dir, f"{seg_id}.npy")
            np.save(save_path, mfcc)

            records.append({
                "segment_id": seg_id,
                "filename": fname,
                "feature_path": save_path,
                "label": label,
            })

    df = pd.DataFrame(records)
    csv_path = os.path.join(os.path.dirname(output_dir), "audio_metadata.csv")
    df.to_csv(csv_path, index=False)

    print(f"\nProcessed {len(df)} segments")
    print(df["label"].value_counts().to_string())
    print(f"Saved: {csv_path}")
    return df


# 2. DATASET

class AudioDataset(Dataset):
    """
    PyTorch Dataset for audio MFCC features.

    Reads previously saved .npy files.
    Splitting into train/val/test is done by unique filename
    (not by segments) — prevents data leakage.

    Labels: drone=1, not_drone=0
    """

    LABEL_MAP = {"drone": 1, "not_drone": 0}

    def __init__(self, metadata_csv: str, split: str = "train", 
                 noise_filter=False, noise_prob=0.5, 
                 noise_factor_range=(0.005, 0.035)):
        
        full_df = pd.read_csv(metadata_csv)
        self.split = split
        self.noise_filter = noise_filter
        self.noise_prob = noise_prob
        self.noise_factor_range = noise_factor_range
        
        # Кодування міток
        self.label_encoder = LabelEncoder()
        full_df['label_encoded'] = self.label_encoder.fit_transform(full_df['label'])
        
        # Розбиття по файлах (запобігання витоку даних)
        file_labels = full_df.groupby("filename")["label"].first().reset_index()
        
        train_files, temp_files = train_test_split(
            file_labels, test_size=0.29, 
            stratify=file_labels["label"], random_state=42
        )
        val_files, test_files = train_test_split(
            temp_files, test_size=0.55, 
            stratify=temp_files["label"], random_state=42
        )

        train_set = set(train_files["filename"])
        val_set = set(val_files["filename"])

        def assign_split(f):
            if f in train_set: return "train"
            if f in val_set: return "val"
            return "test"

        full_df["split"] = full_df["filename"].apply(assign_split)
        self.df = full_df[full_df["split"] == split].reset_index(drop=True)

        print(f"AudioDataset [{split}]: {len(self.df)} segments | "
              f"noise={'always' if noise_filter else (f'prob={noise_prob}' if split=='train' else 'never')}")

    def _add_noise(self, mfcc):
        noise_factor = np.random.uniform(*self.noise_factor_range)
        noise = noise_factor * np.random.randn(*mfcc.shape)
        return mfcc + noise

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mfcc = np.load(row["feature_path"]) # (40, 44)
        
        # Логіка додавання білого шуму
        if self.split == 'train':
            if np.random.rand() < self.noise_prob:
                mfcc = self._add_noise(mfcc)
        elif self.split == 'test' and self.noise_filter:
            mfcc = self._add_noise(mfcc)
        
        mfcc_tensor = torch.FloatTensor(mfcc).unsqueeze(0) # (1, 40, 44)
        return mfcc_tensor, int(row["label_encoded"])


# 3. DATALOADERS

def get_audio_dataloaders(
    metadata_csv: str,
    batch_size: int = 16,
    num_workers: int = 2,
) -> tuple:
    """
    Create train / val / test DataLoaders.

    Args:
        metadata_csv: path to audio_metadata.csv
        batch_size: batch size
        num_workers: number of DataLoader workers

    Returns:
        train_loader, val_loader, test_loader
    """
    train_ds = AudioDataset(metadata_csv, split="train")
    val_ds = AudioDataset(metadata_csv, split="val")
    test_ds = AudioDataset(metadata_csv, split="test")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader
