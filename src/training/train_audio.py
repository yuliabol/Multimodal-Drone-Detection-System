"""
Training the audio CRNN model.

Run:
    python src/training/train_audio.py \
    --data_root data/raw/Drone-detection-dataset/Data \
    --output_dir data/processed \
    --ckpt_dir experiments/checkpoints \
    --results_dir experiments/results/audio \
    --epochs 20 --batch_size 16

Pipeline:
1. preprocess_audio() → .npy + audio_metadata.csv (if not already done)
2. AudioDataset train/val/test
3. Train AudioCRNN
4. Save best_model.pth + graphs
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.data.audio_dataset import preprocess_audio, AudioDataset, get_audio_dataloaders
from src.models.audio_crnn import build_audio_model
from src.utils.visualization import plot_training_curves, plot_confusion_matrix
from src.utils.metrics import compute_classification_metrics, print_metrics
from src.utils.preprocessing import get_device, ensure_dir


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for data, labels in tqdm(loader, desc="  train", leave=False):
        data, labels = data.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return total_loss / len(loader), 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for data, labels in loader:
        data, labels = data.to(device), labels.to(device)
        outputs = model(data)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / len(loader), 100.0 * correct / total, all_preds, all_labels


def train(args):
    device = get_device()
    print(f"  Training Audio CRNN  |  device: {device}")

    ensure_dir(args.ckpt_dir)
    ensure_dir(args.results_dir)

    # 1. Preprocessing
    metadata_csv = os.path.join(args.output_dir, "audio_metadata.csv")
    if not os.path.exists(metadata_csv):
        print("preprocessing audio...")
        preprocess_audio(args.data_root, args.output_dir)
    else:
        print(f"Metadata already exists: {metadata_csv}")

    # 2. DataLoaders
    train_loader, val_loader, test_loader = get_audio_dataloaders(
        metadata_csv, batch_size=args.batch_size
    )

    # 3. Model
    model = build_audio_model(num_classes=2).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: AudioCRNN | Parameters: {num_params:,}\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # 4. Training
    best_acc = 0.0
    history  = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc  = val_acc
            ckpt_path = os.path.join(args.ckpt_dir, "audio_crnn_best.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, ckpt_path)
            print(f"  Saved → {ckpt_path}  (val_acc={val_acc:.2f}%)")

    print(f"\nTraining completed! Best val accuracy: {best_acc:.2f}%")

    # 5. Final test
    ckpt = torch.load(os.path.join(args.ckpt_dir, "audio_crnn_best.pth"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print(classification_report(test_labels, test_preds, target_names=["not_drone", "drone"]))

    metrics = compute_classification_metrics(test_labels, test_preds)
    print_metrics(metrics, "Audio CRNN — Test Results")

    # 6. Plots
    plot_training_curves(
        history["train_loss"], history["val_loss"],
        [a / 100 for a in history["train_acc"]],
        [a / 100 for a in history["val_acc"]],
        save_path=os.path.join(args.results_dir, "audio_training_curves.png"),
        title="Audio CRNN",
    )
    cm = confusion_matrix(test_labels, test_preds)
    plot_confusion_matrix(
        cm,
        save_path=os.path.join(args.results_dir, "audio_confusion_matrix.png"),
        title="Audio CRNN — Test",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/raw/Drone-detection-dataset/Data")
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--ckpt_dir", default="experiments/checkpoints")
    parser.add_argument("--results_dir", default="experiments/results/audio")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    train(args)