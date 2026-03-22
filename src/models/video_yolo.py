"""
YOLO-based video component.

Two usage modes:
    1. DETECTOR (standard YOLO — trained via train_video.py)
    Returns bounding boxes + confidence for each class.
    For late fusion, confidence score of class "drone" is used.

    2. ENCODER (for middle fusion)
    Extracts feature map from YOLOv5 backbone,
    applies Global Average Pooling → projection → embedding 128d.

YOLO classes (4): airplane / bird / drone / helicopter
"""

import torch
import torch.nn as nn
import numpy as np


# 1. YOLO DETECTOR — for inference and late fusion

class YOLODetector:
    """
    Wrapper around trained YOLO model for inference.

    Used in:
        - demo application (bounding boxes on video)
        - late fusion (drone confidence score)
    """

    # names: ['airplane', 'bird', 'drone', 'helicopter'] → drone = 2
    DRONE_CLASS_IDX = 2

    def __init__(self, weights_path: str, model_type: str = "yolov5", conf: float = 0.25):
        self.model_type = model_type
        self.conf = conf
        self.model = self._load_model(weights_path, model_type)

    def _load_model(self, weights_path, model_type):
        if model_type == "yolov5":
            model = torch.hub.load(
                "ultralytics/yolov5", "custom",
                path=weights_path, force_reload=False,
            )
            model.conf = self.conf
            return model
        elif model_type in ("yolov8", "yolov12"):
            from ultralytics import YOLO
            return YOLO(weights_path)
        raise ValueError(f"Unknown type: {model_type}")

    def detect(self, frame: np.ndarray) -> dict:
        if self.model_type == "yolov5":
            return self._detect_yolov5(frame)
        return self._detect_yolov8(frame)

    def _detect_yolov5(self, frame):
        results = self.model(frame)
        detections = results.xyxy[0].cpu().numpy()
        boxes, labels, confidences, drone_conf = [], [], [], 0.0
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            labels.append(int(cls))
            confidences.append(float(conf))
            if int(cls) == self.DRONE_CLASS_IDX:
                drone_conf = max(drone_conf, float(conf))
        return {"boxes": boxes, "labels": labels,
                "confidences": confidences, "drone_conf": drone_conf}

    def _detect_yolov8(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)
        boxes, labels, confidences, drone_conf = [], [], [], 0.0
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                boxes.append(box.xyxy[0].tolist())
                labels.append(cls)
                confidences.append(conf)
                if cls == self.DRONE_CLASS_IDX:
                    drone_conf = max(drone_conf, conf)
        return {"boxes": boxes, "labels": labels,
                "confidences": confidences, "drone_conf": drone_conf}

    def get_drone_confidence_for_clip(self, frames: list, aggregation: str = "max") -> float:
        scores = [self.detect(f)["drone_conf"] for f in frames]
        return float(max(scores)) if aggregation == "max" else float(np.mean(scores))

    def get_drone_conf_for_video(self, path: str, n_frames: int = 8) -> float:
        """
        Extract max drone confidence from a video file by sampling frames.

        Args:
            path: path to video file
            n_frames: number of frames to sample
        Returns:
            max_conf: max confidence found
        """
        import cv2
        try:
            cap = cv2.VideoCapture(path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total == 0:
                cap.release()
                return 0.0
            
            indices = np.linspace(0, total - 1, n_frames, dtype=int)
            max_conf = 0.0
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    res = self.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    max_conf = max(max_conf, res["drone_conf"])
            cap.release()
            return float(max_conf)
        except Exception as e:
            print(f"Error processing video {path}: {e}")
            return 0.0


# 2. YOLO ENCODER — for middle fusion

class YOLOv5Encoder(nn.Module):
    """
    Extracts embedding from the YOLOv5 backbone for middle fusion.

    Input:  (B, N_frames, C, H, W)
    Output: (B, 128)
    """

    BACKBONE_OUT_DIM = 512

    def __init__(self, weights_path: str, freeze: bool = True):
        super().__init__()
        full_model = torch.hub.load(
            "ultralytics/yolov5", "custom",
            path=weights_path, force_reload=False, verbose=False,
        )
        self.backbone = full_model.model.model[:10]
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.proj = nn.Sequential(
            nn.Linear(self.BACKBONE_OUT_DIM, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C, H, W = x.shape
        x = x.view(B * N, C, H, W)
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.mean(dim=[-2, -1])
        features = features.view(B, N, -1).mean(1)
        return self.proj(features)


def load_yolov5_encoder(weights_path: str, device, freeze: bool = True) -> YOLOv5Encoder:
    """Load YOLOv5 encoder for middle fusion"""
    encoder = YOLOv5Encoder(weights_path, freeze=freeze).to(device)
    if freeze:
        encoder.eval()
    print(f"[Video] Loaded YOLOv5 encoder from {weights_path}")
    return encoder