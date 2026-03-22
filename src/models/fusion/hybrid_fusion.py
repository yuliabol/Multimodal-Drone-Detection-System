import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import librosa
import cv2
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

AUDIO_CONFIG = {
    "target_sr": 22050, "segment_duration": 1.0,
    "n_fft": 2048, "hop_length": 512, "n_mfcc": 40, "n_frames": 44,
}
VIDEO_CONFIG = {"target_size": (640, 640), "n_frames": 8}


class AudioNoiseAugmentation:
    def apply_random(self, audio: np.ndarray, noise_level: int = 1) -> np.ndarray:
        return audio + (0.01 * noise_level) * np.random.randn(len(audio))


class HybridFusionDataset(Dataset):
    """
    Dataset for Hybrid Fusion.

    Reads pairs (audio_path, video_path) from CSV.
    video_emb and video_drone_conf are taken from caches precomputed before training.

    Returns:
        audio:            (1, 40, 44)   — MFCC on-the-fly
        video_emb:        (128,)        — from video_cache
        video_drone_conf: scalar tensor — from yolo_conf_cache
        label:            int
        sample_type:      str
    """

    def __init__(
        self,
        df,
        video_cache:     dict,
        yolo_conf_cache: dict,
        audio_config:    dict = None,
        label_encoder           = None,
    ):
        self.df              = df.reset_index(drop=True)
        self.video_cache     = video_cache
        self.yolo_conf_cache = yolo_conf_cache
        self.audio_cfg       = audio_config or AUDIO_CONFIG
        self.audio_aug       = AudioNoiseAugmentation()

        if label_encoder:
            self.label_encoder = label_encoder
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(self.df["class"])

        self.df["label_encoded"] = self.label_encoder.transform(self.df["class"])

    def __len__(self) -> int:
        return len(self.df)

    def _extract_audio(self, path: str, add_noise: bool, noise_level: int) -> torch.Tensor:
        try:
            cfg = self.audio_cfg
            y, sr = librosa.load(path, sr=cfg["target_sr"])
            if add_noise:
                y = self.audio_aug.apply_random(y, noise_level)
            seg_len = int(cfg["segment_duration"] * sr)
            y = y[:seg_len] if len(y) > seg_len else np.pad(y, (0, seg_len - len(y)))
            mfcc = librosa.feature.mfcc(
                y=y, sr=sr, n_mfcc=cfg["n_mfcc"],
                n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
            )
            if mfcc.shape[1] < cfg["n_frames"]:
                mfcc = np.pad(mfcc, ((0, 0), (0, cfg["n_frames"] - mfcc.shape[1])))
            else:
                mfcc = mfcc[:, : cfg["n_frames"]]
            return torch.FloatTensor(mfcc).unsqueeze(0)
        except Exception:
            return torch.zeros(1, 40, 44)

    def __getitem__(self, idx: int) -> dict:
        row     = self.df.iloc[idx]
        a_noise = bool(row.get("audio_noise", False))
        n_level = int(row.get("noise_level", 1))

        audio     = self._extract_audio(row["audio_path"], a_noise, n_level)
        video_emb = self.video_cache.get(row["video_path"], torch.zeros(128))
        yolo_conf = float(self.yolo_conf_cache.get(row["video_path"], 0.0))

        return {
            "audio":            audio,
            "video_emb":        video_emb,
            "video_drone_conf": torch.tensor(yolo_conf, dtype=torch.float),
            "label":            torch.tensor(int(row["label_encoded"]), dtype=torch.long),
            "sample_type":      str(row.get("sample_type", "unknown")),
        }


def precompute_video_embeddings(
    df,
    video_encoder,
    video_config: dict,
    device,
    batch_size:  int = 16,
) -> dict:
    """
    Compute video embeddings for all unique videos once.

    Returns:
        {video_path: embedding_tensor (128,)}
    """
    video_encoder.eval()
    unique_videos = df["video_path"].unique()
    cache         = {}

    video_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(video_config["target_size"]),
        transforms.ToTensor(),
    ])

    def load_video(path: str) -> torch.Tensor:
        n = video_config["n_frames"]
        try:
            cap   = cv2.VideoCapture(path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total == 0:
                cap.release()
                return torch.zeros(n, 3, *video_config["target_size"])
            indices = np.linspace(0, total - 1, n, dtype=int)
            frames  = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames.append(video_transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            cap.release()
            while len(frames) < n:
                frames.append(frames[-1] if frames else torch.zeros(3, *video_config["target_size"]))
            return torch.stack(frames)
        except Exception:
            return torch.zeros(n, 3, *video_config["target_size"])

    print(f"Caching video embeddings for {len(unique_videos)} videos...")
    with torch.no_grad():
        for i in tqdm(range(0, len(unique_videos), batch_size)):
            batch_paths  = unique_videos[i : i + batch_size]
            batch_videos = torch.stack([load_video(p) for p in batch_paths]).to(device)
            embeddings   = video_encoder(batch_videos)
            for path, emb in zip(batch_paths, embeddings):
                cache[path] = emb.cpu()

    print(f"  → Cache ready: {len(cache)} videos")
    return cache


def precompute_yolo_conf(
    df,
    yolo_detector,
    n_frames: int = 8,
) -> dict:
    """
    Compute YOLO drone confidence for all unique videos.

    Returns:
        {video_path: conf_float}
    """
    unique_videos = df["video_path"].unique()
    conf_cache    = {}

    print(f"Caching YOLO confidence for {len(unique_videos)} videos...")
    for path in tqdm(unique_videos):
        conf_cache[path] = yolo_detector.get_drone_conf_for_video(path, n_frames=n_frames)

    nonzero = sum(1 for v in conf_cache.values() if v > 0)
    print(f"  → Non-zero: {nonzero}/{len(conf_cache)} ({100*nonzero/len(conf_cache):.1f}%)")
    return conf_cache


class HybridFusionMLP(nn.Module):
    """
    MLP combiner for Hybrid Fusion.

    Input: concat[audio_emb(128), video_emb(128),
                  audio_drone_prob(1), video_drone_conf(1)] = 258d

    Architecture: 258→128→64→32→2
    """

    def __init__(self, embedding_dim: int = 128, num_classes: int = 2):
        super().__init__()
        input_dim = embedding_dim * 2 + 2  # 258

        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 64),        nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),         nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(
        self,
        audio_emb:        torch.Tensor,  # (B, 128)
        video_emb:        torch.Tensor,  # (B, 128)
        audio_drone_prob: torch.Tensor,  # (B,)
        video_drone_conf: torch.Tensor,  # (B,)
    ) -> torch.Tensor:
        x = torch.cat([
            audio_emb,
            video_emb,
            audio_drone_prob.unsqueeze(1),
            video_drone_conf.unsqueeze(1),
        ], dim=1)
        return self.net(x)


class HybridFusionSystem(nn.Module):
    """
    Full Hybrid Fusion system.

    audio_encoder: Pretrained AudioCRNN
    combiner:      HybridFusionMLP
    """

    def __init__(
        self,
        audio_encoder,
        embedding_dim: int = 128,
        num_classes:   int = 2,
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.combiner      = HybridFusionMLP(embedding_dim, num_classes)

    def forward(
        self,
        audio:            torch.Tensor,  # (B, 1, 40, 44)
        video_emb:        torch.Tensor,  # (B, 128)
        video_drone_conf: torch.Tensor,  # (B,)
    ) -> torch.Tensor:
        # Audio feature extraction and projection
        # We need both embedding and probability
        audio_emb = self.audio_encoder.get_embedding(audio)
        audio_drone_prob = self.audio_encoder.get_drone_prob(audio)

        return self.combiner(
            audio_emb,
            video_emb.to(audio.device),
            audio_drone_prob,
            video_drone_conf.to(audio.device),
        )

    def predict(
        self,
        audio:            torch.Tensor,
        video_emb:        torch.Tensor,
        video_drone_conf: torch.Tensor,
    ) -> tuple:
        """Return (predicted_class, probabilities)."""
        with torch.no_grad():
            logits = self.forward(audio, video_emb, video_drone_conf)
            probs  = torch.softmax(logits, dim=1)
        return probs.argmax(dim=1), probs
