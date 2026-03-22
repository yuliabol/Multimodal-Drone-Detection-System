"""
Building a multimodal dataset and the Dataset class.

Pipeline:
    1. build_splits()              → splits/train_split.csv + splits/test_split.csv
    2. MultiModalDatasetFromCSV    → reads pairs on-the-fly, add noise

Two options for defining a test set:
    A) forbidden_csv вказано → ID from my_final_test_set.csv goes to test
    B) forbidden_csv=None   → random split based on audio_key (test_size=0.2)

Structure:
    audio_key, video_key, audio_path, video_path,
    label, class, is_matched, source,
    audio_noise, video_noise, noise_level, noise_type, sample_type
"""

import os
import numpy as np
import pandas as pd
import librosa
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


MAX_MISMATCHED_PER_SAMPLE = 10
NOISE_LEVELS              = [1, 2, 3]

CLASS_PREFIXES = [
    "engine_idling_", "gun_shot_", "jackhammer_", "drilling_",
    "dog_bark_", "children_playing_", "car_horn_", "air_conditioner_",
    "street_music_", "siren_", "drone_", "helicopter_", "bird_",
    "airplane_", "background_", "github_", "ext_",
]

AUDIO_CONFIG = {"target_sr": 22050, "segment_duration": 1.0,
                "n_fft": 2048, "hop_length": 512, "n_mfcc": 40, "n_frames": 44}
VIDEO_CONFIG = {"target_size": (640, 640), "n_frames": 8}


# 1. Utils

def extract_pure_id(filename: str) -> str:
    """Extract a unique ID from a file name by removing the class prefix"""
    base = os.path.basename(filename)
    name = os.path.splitext(base)[0]
    clean_name = name.lower()

    for p in CLASS_PREFIXES:
        if clean_name.startswith(p):
            result = clean_name.replace(p, "", 1)
            return result if result else name

    if "_" in name:
        parts = name.split("_")
        if any(c.isdigit() for c in parts[-1]):
            return parts[-1]

    return name


def load_forbidden_ids(csv_path: str) -> set:
    """Load forbidden (test) ID from my_final_test_set.csv."""
    if not os.path.exists(csv_path):
        print("  File not found!")
        return set()

    df = pd.read_csv(csv_path)
    col = next(
        (c for c in df.columns if any(k in c.lower() for k in ("file", "path", "name"))),
        df.columns[0],
    )
    ids = {extract_pure_id(str(v)) for v in df[col].dropna()}
    print(f"  Found {len(ids)} unique forbidden ID.")
    print(f"  Samples: {list(ids)[:5]}")
    return ids


def sort_files(dir_path: str, forbidden_ids: set, file_ext: str) -> tuple:
    """Split files into train and test by forbidden_ids"""
    train_files, test_files = [], []
    if not os.path.exists(dir_path):
        return [], []
    for f in os.listdir(dir_path):
        if not f.endswith(file_ext):
            continue
        f_id = extract_pure_id(f)
        item = {"id": f_id, "path": os.path.join(dir_path, f), "file": f}
        (test_files if f_id in forbidden_ids else train_files).append(item)
    return train_files, test_files


def get_class_from_names(audio_name: str, video_name: str) -> tuple:
    """Define label: drone or not_drone."""
    a, v = audio_name.lower(), video_name.lower()
    if "drone"      in a or "drone"      in v: return "mixed_drone", "drone"
    if "bird"       in v: return "bird",       "not_drone"
    if "helicopter" in v: return "helicopter", "not_drone"
    if "airplane"   in v: return "airplane",   "not_drone"
    return "background", "not_drone"


# 2. Pairs generation

def create_pairs(audio_list: list, video_list: list, split_name: str) -> list:
    """
    Create matched and mismatched audio-video pairs.

    matched: audio and video with the same ID
    mismatched: audio + random video with a different ID
    (up to MAX_MISMATCHED_PER_SAMPLE pairs per audio sample)
    """
    vid_map = {v["id"]: v for v in video_list}
    vid_list_copy = video_list.copy()
    pairs = []

    for aud in audio_list:
        # matched
        vid = vid_map.get(aud["id"])
        if vid:
            lbl, bin_cls = get_class_from_names(aud["file"], vid["file"])
            pairs.append({
                "audio_key": aud["id"], "video_key": vid["id"],
                "audio_path": aud["path"], "video_path": vid["path"],
                "label": lbl, "class": bin_cls,
                "is_matched": True, "source": f"matched_{split_name}",
            })

        # mismatched
        np.random.shuffle(vid_list_copy)
        count = 0
        for vid_mis in vid_list_copy:
            if count >= MAX_MISMATCHED_PER_SAMPLE:
                break
            if vid_mis["id"] == aud["id"]:
                continue
            lbl, bin_cls = get_class_from_names(aud["file"], vid_mis["file"])
            pairs.append({
                "audio_key": aud["id"], "video_key": vid_mis["id"],
                "audio_path": aud["path"], "video_path": vid_mis["path"],
                "label": lbl, "class": bin_cls,
                "is_matched": False, "source": f"mismatched_{split_name}",
            })
            count += 1

    matched = sum(1 for p in pairs if p["is_matched"])
    print(f"  [{split_name}] Matched: {matched}, Mismatched: {len(pairs)-matched}")
    return pairs


def apply_augmentations(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """
    Extend the dataset with noise variants.

    Each pair → clean + audio_noise + video_noise + both × NOISE_LEVELS
    """
    if df.empty:
        return df
    print(f"  Augmenting {split_name} ({len(df)} samples)...")
    rows = []
    for _, r in df.iterrows():
        base = r.to_dict()
        rows.append({**base, "audio_noise": False, "video_noise": False,
                     "noise_level": 0, "noise_type": "clean"})
        for lvl in NOISE_LEVELS:
            rows.append({**base, "audio_noise": True,  "video_noise": False,
                         "noise_level": lvl, "noise_type": f"a_{lvl}"})
            rows.append({**base, "audio_noise": False, "video_noise": True,
                         "noise_level": lvl, "noise_type": f"v_{lvl}"})
            rows.append({**base, "audio_noise": True,  "video_noise": True,
                         "noise_level": lvl, "noise_type": f"av_{lvl}"})

    result = pd.DataFrame(rows)
    result["sample_type"] = result.apply(
        lambda x: f"{x['source']}_{x['noise_type']}", axis=1
    )
    print(f"  → {len(result)} samples after augmentation")
    return result


# 3. BUILD SPLITS

def build_splits(
    audio_dir: str,
    video_dir: str,
    output_dir: str,
    forbidden_csv: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Build train/test splits and save to CSV.

    Args:
        audio_dir:     folder with .wav files
        video_dir:     folder with .mp4 files
        output_dir:    where to save splits/
        forbidden_csv: my_final_test_set.csv or None → random split
        test_size:     test size for random split

    Returns:
        (train_csv_path, test_csv_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    # define forbidden_ids
    if forbidden_csv and os.path.exists(forbidden_csv):
        forbidden_ids = load_forbidden_ids(forbidden_csv)
    else:
        print("forbidden_csv not found → random split...")
        all_ids   = [extract_pure_id(f) for f in os.listdir(audio_dir) if f.endswith(".wav")]
        _, test_ids = train_test_split(
            list(set(all_ids)), test_size=test_size, random_state=random_state
        )
        forbidden_ids = set(test_ids)
        print(f"  random test IDs: {len(forbidden_ids)}")

    # sort files
    train_audios, test_audios = sort_files(audio_dir,  forbidden_ids, ".wav")
    train_videos, test_videos = sort_files(video_dir,  forbidden_ids, ".mp4")

    print(f"Train: {len(train_audios)} аудіо, {len(train_videos)} відео")
    print(f"Test:  {len(test_audios)}  аудіо, {len(test_videos)}  відео")

    if len(train_audios) == 0:
        print("Train audio list empty!")
        return None, None

    # pairs generation
    list_train = create_pairs(train_audios, train_videos, "train")
    list_test  = create_pairs(test_audios,  test_videos,  "test")

    df_train = pd.DataFrame(list_train)
    df_test  = pd.DataFrame(list_test)

    # augmentation
    final_train = apply_augmentations(df_train, "train")
    final_test  = apply_augmentations(df_test,  "test")

    # Leakage check
    if not final_train.empty and not final_test.empty:
        leak = set(final_train["audio_key"]).intersection(set(final_test["audio_key"]))
        if leak:
            print(f"FAIL! Leakage: {len(leak)} audio_key.")
        else:
            print(f"SUCCESS! No leakage.")
    else:
        print("One of the datasets is empty, validation is skipped")

    # Saving
    train_csv = os.path.join(output_dir, "train_split.csv")
    test_csv  = os.path.join(output_dir, "test_split.csv")
    final_train.to_csv(train_csv, index=False)
    final_test.to_csv(test_csv,   index=False)

    print(f"\nSaved:")
    print(f"  train: {train_csv}  ({len(final_train)} семплів)")
    print(f"  test:  {test_csv}   ({len(final_test)}  семплів)")
    return train_csv, test_csv


# 4. DATASET

class AudioNoiseAugmentation:
    def add_white_noise(self, audio, noise_factor):
        return audio + noise_factor * np.random.randn(len(audio))

    def apply_random(self, audio, sr, noise_level=1):
        return self.add_white_noise(audio, noise_factor=0.01 * noise_level)


class VideoNoiseAugmentation:
    def add_gaussian_noise(self, frame, noise_std):
        noise = np.random.normal(0, noise_std, frame.shape).astype(np.uint8)
        return np.clip(cv2.add(frame, noise), 0, 255).astype(np.uint8)

    def apply_random(self, frame, noise_level=1):
        return self.add_gaussian_noise(frame, noise_std=10 * noise_level)


class MultiModalDatasetFromCSV(Dataset):
    """
    PyTorch Dataset that reads multimodal pairs from CSV.

    Loads audio and video on-the-fly, applies noise.

    Labels are encoded via LabelEncoder .
    """

    def __init__(
        self,
        df: pd.DataFrame,
        audio_config: dict = None,
        video_config: dict = None,
        label_encoder: LabelEncoder = None,
    ):
        self.df = df.reset_index(drop=True)
        self.audio_cfg = audio_config or AUDIO_CONFIG
        self.video_cfg = video_config or VIDEO_CONFIG

        # LabelEncoder
        if label_encoder:
            self.label_encoder = label_encoder
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(self.df["class"])

        self.df["label_encoded"] = self.label_encoder.transform(self.df["class"])

        self.audio_aug = AudioNoiseAugmentation()
        self.video_aug = VideoNoiseAugmentation()

        self.video_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.video_cfg["target_size"]),
            transforms.ToTensor(),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def extract_audio(self, path: str, add_noise: bool, noise_level: int) -> torch.Tensor:
        try:
            cfg = self.audio_cfg
            y, sr = librosa.load(path, sr=cfg["target_sr"])
            if add_noise:
                y = self.audio_aug.apply_random(y, sr, noise_level)

            seg_len = int(cfg["segment_duration"] * sr)
            y = y[:seg_len] if len(y) > seg_len else np.pad(y, (0, seg_len - len(y)))

            mfcc = librosa.feature.mfcc(
                y=y, sr=sr,
                n_mfcc=cfg["n_mfcc"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
            )
            if mfcc.shape[1] < cfg["n_frames"]:
                mfcc = np.pad(mfcc, ((0, 0), (0, cfg["n_frames"] - mfcc.shape[1])))
            else:
                mfcc = mfcc[:, : cfg["n_frames"]]

            return torch.FloatTensor(mfcc).unsqueeze(0)   # (1, 40, 44)
        except Exception:
            return torch.zeros(1, 40, 44)

    def extract_video(
        self, path: str, add_noise: bool, noise_level: int
    ) -> torch.Tensor:
        n = self.video_cfg["n_frames"]
        try:
            cap = cv2.VideoCapture(path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total == 0:
                cap.release()
                return torch.zeros(n, 3, *self.video_cfg["target_size"])

            indices = np.linspace(0, total - 1, n, dtype=int)
            frames = []

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    if add_noise:
                        frame = self.video_aug.apply_random(frame, noise_level)
                    frames.append(self.video_transform(frame))

            cap.release()

            while len(frames) < n:
                frames.append(frames[-1] if frames else torch.zeros(3, *self.video_cfg["target_size"]))

            return torch.stack(frames)   # (n_frames, 3, H, W)
        except Exception:
            return torch.zeros(n, 3, *self.video_cfg["target_size"])

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        a_noise = bool(row.get("audio_noise", False))
        v_noise = bool(row.get("video_noise", False))
        n_level = int(row.get("noise_level",  1))

        audio = self.extract_audio(row["audio_path"], a_noise, n_level)
        video = self.extract_video(row["video_path"], v_noise, n_level)

        return {
            "audio": audio,
            "video": video,
            "label": torch.tensor(int(row["label_encoded"]), dtype=torch.long),
            "sample_type": str(row.get("sample_type", "unknown")),
        }


# 5. DATALOADERS

def get_multimodal_dataloaders(
    train_csv: str,
    test_csv: str,
    val_size: float = 0.15,
    batch_size: int = 8,
    num_workers: int = 2,
    random_state: int = 42,
) -> tuple:
    """
    Create train / val / test DataLoaders.

    Returns:
        train_loader, val_loader, test_loader, label_encoder
    """
    full_train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    train_df, val_df = train_test_split(
        full_train_df,
        test_size=val_size,
        random_state=random_state,
        stratify=full_train_df["class"],
    )

    print(f"\nData distribution:")
    print(f"  Train: {len(train_df)}")
    print(f"  Val:   {len(val_df)}")
    print(f"  Test:  {len(test_df)}")
    print(f"\nClass balances (Train):\n{train_df['class'].value_counts().to_string()}")

    # fit LabelEncoder only on train
    train_ds = MultiModalDatasetFromCSV(train_df)
    val_ds = MultiModalDatasetFromCSV(val_df,   label_encoder=train_ds.label_encoder)
    test_ds = MultiModalDatasetFromCSV(test_df,  label_encoder=train_ds.label_encoder)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_ds.label_encoder


def compute_class_weights(train_df: pd.DataFrame, label_encoder: LabelEncoder, device) -> torch.Tensor:
    """
    Calculate class weights for CrossEntropyLoss.

    Formula: total / (n_classes * count_per_class)

    Returns:
        tensor with weights (order follows label_encoder.classes_)
    """
    counts = train_df["class"].value_counts()
    total = len(train_df)
    classes = label_encoder.classes_
    n_cls = len(classes)

    weights = []
    for cls in classes:
        count = counts.get(cls, 1)
        weights.append(total / (n_cls * count))

    tensor = torch.tensor(weights, dtype=torch.float).to(device)
    print(f"Class weights: {dict(zip(classes, [f'{w:.3f}' for w in weights]))}")
    return tensor