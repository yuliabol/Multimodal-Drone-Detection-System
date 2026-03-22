"""
Training video models (YOLOv5 / YOLOv8 / YOLOv12).

Run:
    python src/training/train_video.py --model yolov5 --data path/to/data.yaml
    python src/training/train_video.py --model yolov8 --data path/to/data.yaml
    python src/training/train_video.py --model yolov12 --data path/to/data.yaml

Dataset preparation:
    Dataset loaded from Roboflow in YOLO format:
        data/raw/My-First-Project-5/
        ├── train/images/  + train/labels/
        ├── valid/images/  + valid/labels/
        └── test/images/   + test/labels/

    data.yaml:
        nc: 4
        names: ['airplane', 'bird', 'drone', 'helicopter']

Results saved to:
    experiments/checkpoints/yolov5_best.pt (or yolov8 / yolov12)
"""

import os
import sys
import argparse
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.preprocessing import ensure_dir


def train_yolov5(data_yaml: str, ckpt_dir: str, epochs: int, batch: int):
    import subprocess

    run_dir = "experiments/runs/yolov5"
    run_name = "drone_detection"

    cmd = [
        "python", "yolov5/train.py",
        "--img", "640",
        "--batch", str(batch),
        "--epochs", str(epochs),
        "--data", data_yaml,
        "--weights", "yolov5s.pt",
        "--cache",
        "--project", run_dir,
        "--name", run_name,
    ]

    print(f"\nRun YOLOv5 training:\n{' '.join(cmd)}\n")
    result = subprocess.run(cmd, check=True)

    best_src = os.path.join(run_dir, run_name, "weights", "best.pt")
    best_dst = os.path.join(ckpt_dir, "yolov5_best.pt")
    if os.path.exists(best_src):
        shutil.copy(best_src, best_dst)
        print(f"\n Saved → {best_dst}")
    else:
        print(f"[WARN] best.pt not found: {best_src}")


def train_yolov8(data_yaml: str, ckpt_dir: str, epochs: int, batch: int):
    """Training YOLOv8 via ultralytics Python API"""
    from ultralytics import YOLO

    model = YOLO("yolov8s.pt")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=0,
        project="experiments/runs",
        name="yolov8_drone",
        cache=True,
        patience=50,
        save=True,
        plots=True,
        verbose=True,
        amp=False,
    )

    # Validation
    print("\nValidate model...")
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall: {metrics.box.mr:.3f}")

    # Save best.pt
    best_src = "experiments/runs/yolov8_drone/weights/best.pt"
    best_dst = os.path.join(ckpt_dir, "yolov8_best.pt")
    if os.path.exists(best_src):
        shutil.copy(best_src, best_dst)
        print(f"\n Saved → {best_dst}")


def train_yolov12(data_yaml: str, ckpt_dir: str, epochs: int, batch: int):
    """
    Training YOLOv12.

    Needs to install:
        pip install git+https://github.com/sunsmarterjie/yolov12.git
        pip install flash-attn supervision
    """
    from ultralytics import YOLO

    model = YOLO("yolov12s.yaml")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=0,
        project="experiments/runs",
        name="yolov12_drone",
        cache=True,
        patience=50,
        save=True,
        plots=True,
        verbose=True,
    )

    best_src = "experiments/runs/yolov12_drone/weights/best.pt"
    best_dst = os.path.join(ckpt_dir, "yolov12_best.pt")
    if os.path.exists(best_src):
        shutil.copy(best_src, best_dst)
        print(f"\n Saved → {best_dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO video model")
    parser.add_argument(
        "--model", required=True,
        choices=["yolov5", "yolov8", "yolov12"],
        help="Which version of YOLO to train"
    )
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--ckpt_dir", default="experiments/checkpoints")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    ensure_dir(args.ckpt_dir)
    ensure_dir("experiments/runs")

    print(f"  Training {args.model.upper()}")

    if args.model == "yolov5":
        train_yolov5(args.data, args.ckpt_dir, args.epochs, args.batch)
    elif args.model == "yolov8":
        train_yolov8(args.data, args.ckpt_dir, args.epochs, args.batch)
    elif args.model == "yolov12":
        train_yolov12(args.data, args.ckpt_dir, args.epochs, args.batch)