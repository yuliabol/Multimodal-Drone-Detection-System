# Завдання 1
Необхідно проаналізувати структуру та вміст файлів проекту. Перевірити чи все коректно, чи немає помилок, чи все працює так як повинно. Якщо є помилки, то виправити їх. Якщо є зауваження, то виправити їх.

# Завдання 2
Необхідно дописати код для Hybrid Fusion моделі. А саме: 
"""
Hybrid Fusion — найкращий результат дослідження.

Архітектура:
    audio_emb (128d)      — вектор ознак від AudioCRNN
    video_emb (128d)      — вектор ознак від YOLOv5 backbone
    audio_drone_prob (1d) — P(drone) від softmax аудіо моделі
    video_drone_conf (1d) — max confidence від YOLO детектора

    concat → 258d → MLP → 2

Результати (після fine-tuning projection шарів):
    Val accuracy:        97.60%
    Test clean:          90.57%
    Test audio noise:    84.40%
    Test video noise:    90.57%
    Test both noise:     85.00%
    Test overall:        87.88%

Навчання у два етапи:
    1. Frozen encoders    → навчається тільки combiner (lr=1e-3)
    2. Fine-tuning        → розморожуються projection шари (lr=1e-4)
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import librosa
import cv2
from sklearn.preprocessing import LabelEncoder


# ════════════════════════════════════════════════════════════════
# 1. DATASET
# ════════════════════════════════════════════════════════════════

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
    Dataset для Hybrid Fusion.

    Читає пари (audio_path, video_path) з CSV.
    video_emb і video_drone_conf беруться з кешів
    що обчислюються один раз перед навчанням.

    Повертає:
        audio:            (1, 40, 44)   — MFCC on-the-fly
        video_emb:        (128,)        — з video_cache
        video_drone_conf: scalar tensor — з yolo_conf_cache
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


# ════════════════════════════════════════════════════════════════
# 2. КЕШУВАННЯ
# ════════════════════════════════════════════════════════════════

def precompute_video_embeddings(
    df,
    video_encoder,
    video_config: dict,
    device,
    batch_size:  int = 16,
) -> dict:
    """
    Обчислити video embeddings для всіх унікальних відео один раз.

    Returns:
        {video_path: embedding_tensor (128,)}
    """
    from tqdm import tqdm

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

    print(f"Кешування video embeddings для {len(unique_videos)} відео...")
    with torch.no_grad():
        for i in tqdm(range(0, len(unique_videos), batch_size)):
            batch_paths  = unique_videos[i : i + batch_size]
            batch_videos = torch.stack([load_video(p) for p in batch_paths]).to(device)
            embeddings   = video_encoder(batch_videos)
            for path, emb in zip(batch_paths, embeddings):
                cache[path] = emb.cpu()

    print(f"  → Кеш готовий: {len(cache)} відео")
    return cache


def precompute_yolo_conf(
    df,
    yolo_detector,
    n_frames: int = 8,
) -> dict:
    """
    Обчислити YOLO drone confidence для всіх унікальних відео.

    Returns:
        {video_path: conf_float}
    """
    from tqdm import tqdm

    unique_videos = df["video_path"].unique()
    conf_cache    = {}

    print(f"Кешування YOLO confidence для {len(unique_videos)} відео...")
    for path in tqdm(unique_videos):
        conf_cache[path] = yolo_detector.get_drone_conf_for_video(path, n_frames=n_frames)

    nonzero = sum(1 for v in conf_cache.values() if v > 0)
    print(f"  → Ненульових: {nonzero}/{len(conf_cache)} ({100*nonzero/len(conf_cache):.1f}%)")
    return conf_cache


# ════════════════════════════════════════════════════════════════
# 3. МОДЕЛЬ
# ════════════════════════════════════════════════════════════════

class HybridFusionMLP(nn.Module):
    """
    MLP комбайнер для Hybrid Fusion.

    Вхід: concat[audio_emb(128), video_emb(128),
                  audio_drone_prob(1), video_drone_conf(1)] = 258d

    Архітектура: 258→128→64→32→2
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
    Повна Hybrid Fusion система.

    audio_encoder: PretrainedAudioEncoder (заморожений або частково)
    combiner:      HybridFusionMLP (навчається)

    video_emb і video_drone_conf подаються вже обчисленими
    (з кешу) — не через video_encoder у forward().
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
        with torch.no_grad():
            audio_features   = self.audio_encoder.audio_model.get_features(audio)
            audio_emb        = self.audio_encoder.audio_proj(audio_features)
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
        """Повернути (predicted_class, probabilities)."""
        with torch.no_grad():
            logits = self.forward(audio, video_emb, video_drone_conf)
            probs  = torch.softmax(logits, dim=1)
        return probs.argmax(dim=1), probs

"""
Навчання Fusion систем.

Підтримує три варіанти:
    hybrid      — найкращий результат (рекомендований)
    late        — full late fusion з logits від обох голів
    attention   — cross-modal attention fusion

Запуск:
    # Hybrid fusion (рекомендований):
    python src/training/train_fusion.py \\
        --mode hybrid \\
        --audio_ckpt  experiments/checkpoints/audio_crnn_best.pth \\
        --video_ckpt  experiments/checkpoints/yolov5_best.pt \\
        --train_csv   data/processed/splits/train_split.csv \\
        --test_csv    data/processed/splits/test_split.csv \\
        --ckpt_dir    experiments/checkpoints \\
        --results_dir experiments/results/fusion

    # Full late fusion:
    python src/training/train_fusion.py --mode late ...

    # Attention fusion:
    python src/training/train_fusion.py --mode attention ...

Передумова:
    1. Навчена аудіо модель (train_audio.py)
    2. Навчена відео модель (train_video.py)
    3. Згенеровані splits (build_splits.py)
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.audio_crnn import load_audio_encoder
from src.models.video_yolo import YOLOv5VideoEncoder, YOLODetector
from src.models.fusion.hybrid_fusion import (
    HybridFusionSystem, HybridFusionDataset,
    precompute_video_embeddings, precompute_yolo_conf,
)
from src.models.fusion.late_fusion import FullLateFusionSystem
from src.models.fusion.attention_fusion import AttentionFusionSystem, analyze_attention_weights
from src.data.multimodal_dataset import compute_class_weights
from src.utils.preprocessing import get_device, ensure_dir


# ════════════════════════════════════════════════════════════════
# ДОПОМІЖНІ ФУНКЦІЇ
# ════════════════════════════════════════════════════════════════

def get_dataloaders(train_df, val_df, test_df, video_cache, yolo_conf_cache,
                    batch_size, num_workers):
    """Створити DataLoader-и для hybrid/attention/late fusion."""
    from sklearn.preprocessing import LabelEncoder

    train_ds = HybridFusionDataset(train_df, video_cache, yolo_conf_cache)
    val_ds   = HybridFusionDataset(val_df,   video_cache, yolo_conf_cache,
                                    label_encoder=train_ds.label_encoder)
    test_ds  = HybridFusionDataset(test_df,  video_cache, yolo_conf_cache,
                                    label_encoder=train_ds.label_encoder)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                               num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                               num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_ds.label_encoder


def make_subset_loader(subset_df, video_cache, yolo_conf_cache,
                       label_encoder, batch_size, num_workers):
    ds     = HybridFusionDataset(subset_df, video_cache, yolo_conf_cache,
                                  label_encoder=label_encoder)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


# ════════════════════════════════════════════════════════════════
# TRAIN / EVAL LOOPS
# ════════════════════════════════════════════════════════════════

def train_epoch_hybrid(model, loader, criterion, optimizer, device):
    model.combiner.train()
    model.audio_encoder.eval()
    for p in model.audio_encoder.audio_proj.parameters():
        p.requires_grad_(True)

    total_loss, correct, total = 0.0, 0, 0
    for batch in tqdm(loader, desc="  train", leave=False):
        audio     = batch["audio"].to(device)
        video_emb = batch["video_emb"].to(device)
        v_conf    = batch["video_drone_conf"].to(device)
        labels    = batch["label"].to(device)

        optimizer.zero_grad()
        outputs = model(audio, video_emb, v_conf)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, pred = outputs.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


def train_epoch_late(model, loader, criterion, optimizer, device, aux_weight=0.3):
    model.fusion.train()
    model.audio_encoder.eval()

    total_loss, correct, total = 0.0, 0, 0
    for batch in tqdm(loader, desc="  train", leave=False):
        audio     = batch["audio"].to(device)
        video_emb = batch["video_emb"].to(device)
        labels    = batch["label"].to(device)

        optimizer.zero_grad()
        final_logits, audio_logits, video_logits = model(audio, video_emb)

        loss = (criterion(final_logits, labels)
                + aux_weight * criterion(audio_logits, labels)
                + aux_weight * criterion(video_logits, labels))
        loss.backward()
        optimizer.step()

        total_loss += criterion(final_logits, labels).item()
        _, pred = final_logits.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


def train_epoch_attention(model, loader, criterion, optimizer, device):
    model.fusion.train()
    model.audio_encoder.eval()

    total_loss, correct, total = 0.0, 0, 0
    for batch in tqdm(loader, desc="  train", leave=False):
        audio     = batch["audio"].to(device)
        video_emb = batch["video_emb"].to(device)
        labels    = batch["label"].to(device)

        optimizer.zero_grad()
        logits, _ = model(audio, video_emb)
        loss      = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, pred = logits.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, mode="hybrid"):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels      = [], []

    for batch in tqdm(loader, desc="  eval", leave=False):
        audio     = batch["audio"].to(device)
        video_emb = batch["video_emb"].to(device)
        labels    = batch["label"].to(device)

        if mode == "hybrid":
            v_conf  = batch["video_drone_conf"].to(device)
            outputs = model(audio, video_emb, v_conf)
        elif mode == "late":
            outputs, _, _ = model(audio, video_emb)
        elif mode == "attention":
            outputs, _ = model(audio, video_emb)
        else:
            raise ValueError(f"Невідомий mode: {mode}")

        loss = criterion(outputs, labels)
        total_loss += loss.item()
        _, pred = outputs.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()
        all_preds.extend(pred.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / len(loader), 100.0 * correct / total, all_preds, all_labels


# ════════════════════════════════════════════════════════════════
# ОЦІНКА НА 4 ТЕСТОВИХ ПІДВИБІРКАХ
# ════════════════════════════════════════════════════════════════

def evaluate_four_subsets(model, test_df, video_cache, yolo_conf_cache,
                           label_encoder, criterion, device, mode,
                           results_dir, batch_size, num_workers):
    """
    Оцінити модель на 4 тестових підвибірках:
        1. Clean
        2. Audio noise
        3. Video noise
        4. Both noise
    """
    classes = label_encoder.classes_
    subsets = {
        "1. Clean":       test_df[test_df["noise_type"] == "clean"],
        "2. Audio noise": test_df[test_df["noise_type"].str.startswith("a_")],
        "3. Video noise": test_df[test_df["noise_type"].str.startswith("v_")],
        "4. Both noise":  test_df[test_df["noise_type"].str.startswith("av_")],
    }

    results = {}
    for name, subset_df in subsets.items():
        loader = make_subset_loader(
            subset_df, video_cache, yolo_conf_cache,
            label_encoder, batch_size, num_workers
        )
        _, acc, preds, labels = evaluate(model, loader, criterion, device, mode)

        print(f"\n{'='*50}")
        print(f"  {name}  —  Accuracy: {acc:.2f}%")
        print(f"{'='*50}")
        print(classification_report(labels, preds, target_names=classes))

        results[name] = {
            "acc":    acc,
            "preds":  preds,
            "labels": labels,
            "cm":     confusion_matrix(labels, preds),
        }

    # Confusion matrices
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    for col, (name, v) in enumerate(results.items()):
        cm      = v["cm"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        for row, (data, fmt, title) in enumerate([
            (cm,      "d",   "Абсолютні"),
            (cm_norm, ".2f", "Нормалізована"),
        ]):
            sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                        xticklabels=classes, yticklabels=classes,
                        ax=axes[row, col])
            axes[row, col].set_title(f"{name}\n{title}")
            axes[row, col].set_xlabel("Передбачений")
            axes[row, col].set_ylabel("Справжній")

    plt.suptitle(f"{mode.capitalize()} Fusion — Confusion Matrices",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(results_dir, f"{mode}_fusion_all_cm.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nConfusion matrices → {cm_path}")

    # Bar chart
    plt.figure(figsize=(10, 5))
    names = list(results.keys())
    accs  = [results[n]["acc"] for n in names]
    colors = ["green", "orange", "steelblue", "red"]
    bars  = plt.bar(names, accs, color=colors, alpha=0.8)
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{acc:.1f}%", ha="center", va="bottom", fontweight="bold")
    plt.title(f"{mode.capitalize()} Fusion — Accuracy по типах шуму")
    plt.ylabel("Accuracy (%)")
    plt.ylim(70, 100)
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    bar_path = os.path.join(results_dir, f"{mode}_fusion_noise_comparison.png")
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    return results


# ════════════════════════════════════════════════════════════════
# ГРАФІКИ НАВЧАННЯ
# ════════════════════════════════════════════════════════════════

def plot_training_history(history: dict, mode: str, results_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train")
    axes[0].plot(epochs, history["val_loss"],   "r-o", markersize=4, label="Val")
    axes[0].set_title(f"{mode.capitalize()} Fusion — Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train")
    axes[1].plot(epochs, history["val_acc"],   "r-o", markersize=4, label="Val")
    axes[1].set_title(f"{mode.capitalize()} Fusion — Accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"{mode.capitalize()} Fusion — Training History",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(results_dir, f"{mode}_fusion_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves → {path}")


# ════════════════════════════════════════════════════════════════
# ГОЛОВНА ФУНКЦІЯ НАВЧАННЯ
# ════════════════════════════════════════════════════════════════

def train(args):
    from torch.utils.data import DataLoader

    device = get_device()
    ensure_dir(args.ckpt_dir)
    ensure_dir(args.results_dir)

    print(f"\n{'='*55}")
    print(f"  {args.mode.upper()} Fusion  |  device: {device}")
    print(f"{'='*55}\n")

    # ── Завантаження даних ────────────────────────────────
    full_train_df = pd.read_csv(args.train_csv)
    test_df       = pd.read_csv(args.test_csv)

    train_df, val_df = train_test_split(
        full_train_df, test_size=0.15, random_state=42,
        stratify=full_train_df["class"],
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # ── Завантаження енкодерів ────────────────────────────
    audio_encoder = load_audio_encoder(
        checkpoint_path=args.audio_ckpt,
        device=device,
        num_classes_pretrained=3,
        variant="large",
        freeze=True,
    )
    video_encoder = YOLOv5VideoEncoder(
        yolo_path=args.video_ckpt,
        embedding_dim=128,
        freeze=True,
    ).to(device)

    # ── Кешування ────────────────────────────────────────
    all_df = pd.concat([train_df, val_df, test_df])

    video_cache = precompute_video_embeddings(
        all_df, video_encoder,
        {"target_size": (640, 640), "n_frames": 8},
        device,
    )

    yolo_detector   = YOLODetector(args.video_ckpt, model_type="yolov5")
    yolo_conf_cache = precompute_yolo_conf(all_df, yolo_detector)

    # ── DataLoaders ───────────────────────────────────────
    train_loader, val_loader, test_loader, label_enc = get_dataloaders(
        train_df, val_df, test_df,
        video_cache, yolo_conf_cache,
        args.batch_size, args.num_workers,
    )
    classes = label_enc.classes_
    print(f"Класи: {classes}")

    # ── Модель ────────────────────────────────────────────
    if args.mode == "hybrid":
        model = HybridFusionSystem(
            audio_encoder, embedding_dim=128, num_classes=len(classes)
        ).to(device)
        optimizer = torch.optim.Adam([
            {"params": model.combiner.parameters(),                "lr": 1e-3},
            {"params": audio_encoder.audio_proj.parameters(),     "lr": 1e-4},
            {"params": video_encoder.projection.parameters(),     "lr": 1e-4},
        ])
        train_fn = train_epoch_hybrid

    elif args.mode == "late":
        model = FullLateFusionSystem(
            audio_encoder, embedding_dim=128, num_classes=len(classes)
        ).to(device)
        optimizer = torch.optim.Adam(
            model.fusion.parameters(), lr=1e-3
        )
        train_fn = lambda m, l, c, o, d: train_epoch_late(m, l, c, o, d, aux_weight=0.3)

    elif args.mode == "attention":
        model = AttentionFusionSystem(
            audio_encoder, embedding_dim=128, num_classes=len(classes)
        ).to(device)
        optimizer = torch.optim.Adam(
            model.fusion.parameters(), lr=1e-3
        )
        train_fn = train_epoch_attention

    else:
        raise ValueError(f"Невідомий mode: {args.mode}")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, verbose=True
    )
    weight_tensor = compute_class_weights(train_df, label_enc, device)
    criterion     = nn.CrossEntropyLoss(weight=weight_tensor)

    # ── Training loop ─────────────────────────────────────
    best_val_acc = 0.0
    patience     = 0
    save_path    = os.path.join(args.ckpt_dir, f"fusion_{args.mode}_best.pth")
    history      = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        t_loss, t_acc = train_fn(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, _, _ = evaluate(model, val_loader, criterion, device, args.mode)

        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"Train: {t_loss:.4f} / {t_acc:.2f}% | "
              f"Val: {v_loss:.4f} / {v_acc:.2f}%  (Best: {best_val_acc:.2f}%)")

        scheduler.step(v_acc)

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            patience     = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_acc": v_acc, "label_classes": list(classes)}, save_path)
            print(f"  ✓ Збережено → {save_path}")
        else:
            patience += 1
            if patience >= args.patience:
                print(f"\nEarly stopping на epoch {epoch}")
                break

    # ── Фінальна оцінка ───────────────────────────────────
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, test_acc, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device, args.mode
    )
    print(f"\nTest Accuracy (overall): {test_acc:.2f}%")
    print(classification_report(test_labels, test_preds, target_names=classes))

    # ── Графіки та оцінка на 4 підвибірках ───────────────
    plot_training_history(history, args.mode, args.results_dir)

    evaluate_four_subsets(
        model, test_df, video_cache, yolo_conf_cache,
        label_enc, criterion, device, args.mode,
        args.results_dir, args.batch_size, args.num_workers,
    )

    # Attention weights аналіз (тільки для attention mode)
    if args.mode == "attention":
        analyze_attention_weights(model, test_loader, device, list(classes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fusion Models")
    parser.add_argument("--mode",        choices=["hybrid", "late", "attention"],
                        default="hybrid", help="Тип fusion")
    parser.add_argument("--audio_ckpt",  required=True)
    parser.add_argument("--video_ckpt",  required=True)
    parser.add_argument("--train_csv",   required=True)
    parser.add_argument("--test_csv",    required=True)
    parser.add_argument("--ckpt_dir",    default="experiments/checkpoints")
    parser.add_argument("--results_dir", default="experiments/results/fusion")
    parser.add_argument("--epochs",      type=int, default=15)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--patience",    type=int, default=7)
    args = parser.parse_args()
    train(args)

Треба це інтегрувати в існуючий код. Додатково перевір чи все добре, чи проект працює коректно. Якщо ні, то виправ. Також додай документацію до коду. Можна додати ще якісь покращення, якщо вважаєш за потрібне.