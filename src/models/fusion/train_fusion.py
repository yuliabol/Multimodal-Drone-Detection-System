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
from src.models.video_yolo import YOLOv5Encoder, YOLODetector, load_yolov5_encoder
from src.models.fusion.hybrid_fusion import (
    HybridFusionSystem, HybridFusionDataset,
    precompute_video_embeddings, precompute_yolo_conf,
)
from src.data.multimodal_dataset import compute_class_weights
from src.utils.preprocessing import get_device, ensure_dir


# ════════════════════════════════════════════════════════════════
# 1. DATALOADERS & UTILS
# ════════════════════════════════════════════════════════════════

def get_dataloaders(train_df, val_df, test_df, video_cache, yolo_conf_cache,
                    batch_size, num_workers):
    """Create DataLoaders for hybrid fusion."""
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
    ds = HybridFusionDataset(subset_df, video_cache, yolo_conf_cache,
                              label_encoder=label_encoder)
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)


# ════════════════════════════════════════════════════════════════
# 2. TRAIN / EVAL LOOPS
# ════════════════════════════════════════════════════════════════

def train_epoch_hybrid(model, loader, criterion, optimizer, device):
    model.train()
    # Audio encoder part (except projection) should be eval
    model.audio_encoder.eval()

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


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels      = [], []

    for batch in tqdm(loader, desc="  eval", leave=False):
        audio     = batch["audio"].to(device)
        video_emb = batch["video_emb"].to(device)
        v_conf    = batch["video_drone_conf"].to(device)
        labels    = batch["label"].to(device)

        outputs = model(audio, video_emb, v_conf)
        loss    = criterion(outputs, labels)
        
        total_loss += loss.item()
        _, pred = outputs.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()
        all_preds.extend(pred.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / len(loader), 100.0 * correct / total, all_preds, all_labels


# ════════════════════════════════════════════════════════════════
# 3. EXTRA EVALUATION
# ════════════════════════════════════════════════════════════════

def evaluate_on_subsets(model, test_df, video_cache, yolo_conf_cache,
                        label_encoder, criterion, device, results_dir,
                        batch_size, num_workers):
    """Evaluate on 4 noisiness subsets."""
    ensure_dir(results_dir)
    classes = label_encoder.classes_
    subsets = {
        "1. Clean":       test_df[test_df["noise_type"] == "clean"] if "noise_type" in test_df.columns else test_df,
        "2. Audio noise": test_df[test_df["noise_type"].str.startswith("a_")] if "noise_type" in test_df.columns else pd.DataFrame(),
        "3. Video noise": test_df[test_df["noise_type"].str.startswith("v_")] if "noise_type" in test_df.columns else pd.DataFrame(),
        "4. Both noise":  test_df[test_df["noise_type"].str.startswith("av_")] if "noise_type" in test_df.columns else pd.DataFrame(),
    }

    results = {}
    for name, df in subsets.items():
        if df.empty: continue
        loader = make_subset_loader(df, video_cache, yolo_conf_cache, label_encoder, batch_size, num_workers)
        _, acc, preds, labels = evaluate(model, loader, criterion, device)
        print(f"  {name:15} | Accuracy: {acc:6.2f}% | N: {len(df)}")
        results[name] = acc

    # Save comparison plot
    if results:
        plt.figure(figsize=(10, 6))
        sns.barplot(x=list(results.keys()), y=list(results.values()))
        plt.title("Hybrid Fusion Accuracy by Noise Type")
        plt.ylabel("Accuracy (%)")
        plt.ylim(0, 100)
        plt.savefig(os.path.join(results_dir, "hybrid_fusion_subsets.png"))
        plt.close()


# ════════════════════════════════════════════════════════════════
# 4. MAIN TRAINING
# ════════════════════════════════════════════════════════════════

def train(args):
    from torch.utils.data import DataLoader
    device = get_device()
    ensure_dir(args.ckpt_dir)
    ensure_dir(args.results_dir)

    print(f"\n{'='*55}")
    print(f"  HYBRID Fusion  |  device: {device}")
    print(f"{'='*55}\n")

    # 1. Load Data
    full_train_df = pd.read_csv(args.train_csv)
    test_df       = pd.read_csv(args.test_csv)

    train_df, val_df = train_test_split(
        full_train_df, test_size=0.15, random_state=42,
        stratify=full_train_df["class"] if "class" in full_train_df.columns else None
    )
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # 2. Load Encoders
    audio_encoder = load_audio_encoder(args.audio_ckpt, device)
    video_encoder = load_yolov5_encoder(args.video_ckpt, device, freeze=True)

    # 3. Caching
    all_df = pd.concat([train_df, val_df, test_df])
    video_cache = precompute_video_embeddings(
        all_df, video_encoder,
        {"target_size": (640, 640), "n_frames": 8},
        device
    )
    yolo_detector = YOLODetector(args.video_ckpt)
    yolo_conf_cache = precompute_yolo_conf(all_df, yolo_detector)

    # 4. DataLoaders
    train_loader, val_loader, test_loader, label_enc = get_dataloaders(
        train_df, val_df, test_df, video_cache, yolo_conf_cache,
        args.batch_size, args.num_workers
    )
    classes = label_enc.classes_

    # 5. Model & Criterion
    model = HybridFusionSystem(audio_encoder, num_classes=len(classes)).to(device)
    weight_tensor = compute_class_weights(train_df, label_enc, device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    # ════════════════════════════════════════════════════════════
    # STAGE 1: Train ONLY Combiner
    # ════════════════════════════════════════════════════════════
    print("\n[Stage 1] Training only combiner (lr=1e-3)...")
    for p in model.audio_encoder.parameters(): p.requires_grad = False
    optimizer = torch.optim.Adam(model.combiner.parameters(), lr=1e-3)
    
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t_loss, t_acc = train_epoch_hybrid(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:2d} | Train: {t_acc:.2f}% | Val: {v_acc:.2f}%")
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            save_path = os.path.join(args.ckpt_dir, "hybrid_fusion_stage1_best.pth")
            torch.save(model.state_dict(), save_path)

    # ════════════════════════════════════════════════════════════
    # STAGE 2: Fine-tuning (Unfreeze Projection Layers)
    # ════════════════════════════════════════════════════════════
    print("\n[Stage 2] Fine-tuning projection layers (lr=1e-4)...")
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "hybrid_fusion_stage1_best.pth")))
    
    # We want to unfreeze projection layers if they exist
    # In AudioCRNN it's embedding_proj
    for p in model.audio_encoder.embedding_proj.parameters(): p.requires_grad = True
    
    # Update optimizer for both combiner and projection
    optimizer = torch.optim.Adam([
        {"params": model.combiner.parameters(), "lr": 1e-4},
        {"params": model.audio_encoder.embedding_proj.parameters(), "lr": 1e-4},
    ])

    for epoch in range(1, args.ft_epochs + 1):
        t_loss, t_acc = train_epoch_hybrid(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"FT Epoch {epoch:2d} | Train: {t_acc:.2f}% | Val: {v_acc:.2f}%")
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            save_path = os.path.join(args.ckpt_dir, "hybrid_fusion_best.pth")
            torch.save(model.state_dict(), save_path)

    # Final Evaluation
    print("\n[Final Evaluation] Performance on test set:")
    model.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "hybrid_fusion_best.pth")))
    _, test_acc, preds, labels = evaluate(model, test_loader, criterion, device)
    print(f"Overall Test Accuracy: {test_acc:.2f}%")
    print(classification_report(labels, preds, target_names=classes))
    
    evaluate_on_subsets(model, test_df, video_cache, yolo_conf_cache,
                        label_enc, criterion, device, args.results_dir,
                        args.batch_size, args.num_workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid Fusion")
    parser.add_argument("--audio_ckpt", required=True)
    parser.add_argument("--video_ckpt", required=True)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--ckpt_dir", default="experiments/checkpoints")
    parser.add_argument("--results_dir", default="experiments/results/fusion")
    parser.add_argument("--epochs", type=int, default=10, help="Stage 1 epochs")
    parser.add_argument("--ft_epochs", type=int, default=10, help="Stage 2 epochs")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    train(args)