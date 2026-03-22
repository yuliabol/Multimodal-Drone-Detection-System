"""
Multimodal Drone Detection Demo
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import librosa
import librosa.display
import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms
import tempfile
import time

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models.video_yolo import YOLODetector


CKPT_DIR   = os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments", "checkpoints")
AUDIO_CKPT = os.path.join(CKPT_DIR, "audio_crnn_best.pth")
VIDEO_CKPT = os.path.join(CKPT_DIR, "yolov5_best.pt")

AUDIO_CFG = {
    "target_sr":        22050,
    "segment_duration": 1.0,
    "n_fft":            2048,
    "hop_length":       512,
    "n_mfcc":           40,
    "n_frames":         44,
}
VIDEO_CFG = {"n_frames": 8}

# YOLO classes
YOLO_CLASS_NAMES = ["not_drone", "not_drone", "drone", "not_drone"]
YOLO_DRONE_IDX   = 2

# Colour per class: airplane=yellow, bird=green, drone=red, helicopter=blue
BOX_COLORS = {
    0: (255, 200,  50),
    1: ( 255, 200,  50),
    2: (255,  50,  50),
    3: ( 255, 200,  50),
}
NON_DRONE_YOLO_CLASSES = {0, 1, 3}   # airplane, bird, helicopter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class AudioCRNN(nn.Module):
    """
    Architecture matching audio_crnn_best.pth:
      Conv2d(1→16, k=5) → MaxPool(5,s=2) → BN16
      LSTM(288, hidden=32, batch_first)
      classifier: Flatten → Linear(640→32) → ReLU → Dropout(0.3) → Linear(32→3)
    """

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(5, stride=2),
            nn.BatchNorm2d(16),
        )
        self.lstm = nn.LSTM(input_size=16 * 18, hidden_size=32, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 20, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )
        self.num_classes = num_classes

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block(x)                       # (B, 16, 18, 20)
        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, W, C * H)  # (B, 20, 288)
        return self.lstm(x)[0]                       # (B, 20, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._features(x))

    def get_all_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities for all classes (B, num_classes)."""
        return torch.softmax(self.forward(x), dim=1)

    def get_drone_prob(self, x: torch.Tensor) -> float:
        probs = self.get_all_probs(x)   
        return probs[0, 1].item()


_audio_encoder  = None
_yolo_detector  = None
_models_ok      = False
_load_error     = ""


def _load_models():
    global _audio_encoder, _yolo_detector, _models_ok, _load_error
    try:
        print(f"[Init] device={device}")

        _audio_encoder = AudioCRNN(num_classes=3)
        ckpt = torch.load(AUDIO_CKPT, map_location=device, weights_only=True)
        state = ckpt.get("model_state_dict", ckpt)
        _audio_encoder.load_state_dict(state, strict=False)
        _audio_encoder.to(device).eval()
        for p in _audio_encoder.parameters():
            p.requires_grad_(False)
        print("[Audio] Encoder loaded.")

        _yolo_detector = YOLODetector(VIDEO_CKPT, model_type="yolov5", conf=0.25)
        print("[Video] YOLO detector loaded.")

        _models_ok = True
        return True, ""
    except Exception as e:
        import traceback
        _load_error = traceback.format_exc()
        print(f"[Error] {e}")
        return False, str(e)


def load_audio_safely(path, sr=None):
    """
    Robust way to load audio from video or audio files.
    First tries librosa, then uses ffmpeg to extract wav if needed.
    """
    try:
        # Try direct load
        y, loaded_sr = librosa.load(path, sr=sr, mono=True)
        return y, loaded_sr
    except Exception as e:
        print(f"[Audio] Direct load failed, trying ffmpeg: {e}")
        try:
            # Fallback: extract to temp wav
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            
            os.system(f'ffmpeg -y -i "{path}" -vn -acodec pcm_s16le -ar {sr or 22050} -ac 1 "{tmp_path}" > /dev/null 2>&1')
            y, loaded_sr = librosa.load(tmp_path, sr=sr, mono=True)
            
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return y, loaded_sr
        except Exception as e2:
            print(f"[Audio] Ffmpeg fallback failed: {e2}")
            raise e2

def extract_mfcc(video_path: str) -> torch.Tensor:
    """Return MFCC tensor (1, 40, 44)."""
    try:
        cfg = AUDIO_CFG
        y, sr = load_audio_safely(video_path, sr=cfg["target_sr"])
        seg_len = int(cfg["segment_duration"] * sr)
        y = y[:seg_len] if len(y) >= seg_len else np.pad(y, (0, seg_len - len(y)))
        mfcc = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=cfg["n_mfcc"],
            n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
        )
        if mfcc.shape[1] < cfg["n_frames"]:
            mfcc = np.pad(mfcc, ((0, 0), (0, cfg["n_frames"] - mfcc.shape[1])))
        else:
            mfcc = mfcc[:, :cfg["n_frames"]]
        return torch.FloatTensor(mfcc).unsqueeze(0)   # (1, 40, 44)
    except Exception as e:
        print(f"[Audio] MFCC failed: {e}")
        return torch.zeros(1, 40, 44)


def plot_spectrogram(video_path: str):
    try:
        y, sr = load_audio_safely(video_path, sr=22050)
        S    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)
        fig, ax = plt.subplots(figsize=(10, 3))
        librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel",
                                 ax=ax, cmap="magma")
        ax.set_title("Mel-Spectrogram", color="white", fontsize=11)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")
        ax.xaxis.label.set_color("white")
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        plt.tight_layout()
        
        # Use a unique temporary file to avoid Gradio caching
        tmp_fd, path = tempfile.mkstemp(suffix=".png", prefix="spec_")
        os.close(tmp_fd)
        
        plt.savefig(path, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return path
    except Exception as e:
        print(f"[Audio] Spectrogram failed: {e}")
        return None


def extract_frames(video_path: str, n: int = 8) -> list:
    frames = []
    try:
        cap   = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total == 0:
            cap.release()
            return frames
        indices = np.linspace(0, total - 1, n, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    except Exception as e:
        print(f"[Video] Frame extraction: {e}")
    return frames


def draw_boxes(frame: np.ndarray, detections: dict) -> Image.Image:
    img  = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    for box, cls_idx, conf in zip(
        detections.get("boxes", []),
        detections.get("labels", []),
        detections.get("confidences", []),
    ):
        x1, y1, x2, y2 = box
        color = BOX_COLORS.get(cls_idx, (200, 200, 200))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        name  = YOLO_CLASS_NAMES[cls_idx] if cls_idx < len(YOLO_CLASS_NAMES) else str(cls_idx)
        label = f"{name} {conf:.2f}"
        tw = len(label) * 7 + 4
        draw.rectangle([x1, max(0, y1 - 18), x1 + tw, y1], fill=color)
        draw.text((x1 + 2, max(0, y1 - 16)), label, fill=(0, 0, 0))
    return img


def run_yolo_on_frames(frames: list) -> tuple:
    """
    Returns:
        drone_conf   – max YOLO confidence for drone class across all frames
        other_conf   – max YOLO confidence for non-drone classes across all frames
        best_class   – name of highest-confidence detected class
        annotated    – list of PIL images with boxes drawn
    """
    if _yolo_detector is None or not frames:
        return 0.0, 0.0, "unknown", [Image.fromarray(f) for f in frames]

    max_per_class: dict = {}   # {class_idx: max_conf}
    annotated = []

    for frame in frames:
        try:
            det = _yolo_detector.detect(frame)
            for cls_idx, conf in zip(det.get("labels", []), det.get("confidences", [])):
                max_per_class[cls_idx] = max(max_per_class.get(cls_idx, 0.0), conf)
            annotated.append(draw_boxes(frame, det))
        except Exception as e:
            print(f"[YOLO] {e}")
            annotated.append(Image.fromarray(frame))

    drone_conf = max_per_class.get(YOLO_DRONE_IDX, 0.0)
    other_conf = max(
        (max_per_class.get(c, 0.0) for c in NON_DRONE_YOLO_CLASSES), default=0.0
    )
    best_cls_idx = max(max_per_class, key=max_per_class.get) if max_per_class else -1
    best_class   = (
        YOLO_CLASS_NAMES[best_cls_idx]
        if 0 <= best_cls_idx < len(YOLO_CLASS_NAMES) else "none"
    )

    return drone_conf, other_conf, best_class, annotated


def compute_fusion_score(
    audio_prob: float,
    drone_conf: float,
    other_conf: float,
) -> float:
    """
    Hybrid ensemble
    """
    if other_conf > 0 and other_conf >= drone_conf * 1.2:
        visual_penalty = 1.0 - min(other_conf / (drone_conf + 0.05), 3.0) * 0.2
        visual_penalty = max(visual_penalty, 0.0)
        score = 0.5 * audio_prob * visual_penalty + 0.5 * drone_conf
    else:
        score = 0.4 * audio_prob + 0.6 * drone_conf

    return float(np.clip(score, 0.0, 1.0))


def analyze_input(video_file):
    if not video_file:
        return (None, None, 0.0, 0.0, 0.0,
                "No Input", "Upload a video file and press START SCAN.")

    if not _models_ok:
        ok, err = _load_models()
        if not ok:
            return (None, None, 0.0, 0.0, 0.0,
                    "❌ Model Load Error", f"Could not load models:\n{err}")

    # ── Audio ──────────────────────────────────────────────────
    spec_path = plot_spectrogram(video_file)
    mfcc = extract_mfcc(video_file).unsqueeze(0).to(device)   # (1, 1, 40, 44)

    with torch.no_grad():
        all_probs = _audio_encoder.get_all_probs(mfcc)[0]          # (3,)
        audio_prob = _audio_encoder.get_drone_prob(mfcc)             # scalar float
    audio_probs_str = "  ".join(
        f"cls{i}={all_probs[i].item() * 100:.1f}%" for i in range(len(all_probs))
    )

    # ── Video ──────────────────────────────────────────────────
    frames = extract_frames(video_file, n=VIDEO_CFG["n_frames"])
    if not frames:
        return (spec_path, [], audio_prob, 0.0, audio_prob,
                "Video Unreadable", "Could not read video frames.")

    drone_conf, other_conf, best_yolo_class, annotated = run_yolo_on_frames(frames)

    # ── Smart Fusion ───────────────────────────────────────────
    fusion_score = compute_fusion_score(audio_prob, drone_conf, other_conf)

    # ── Decision ───────────────────────────────────────────────
    if fusion_score > 0.72:
        status = "DRONE DETECTED — HIGH CONFIDENCE"
    elif fusion_score > 0.50:
        status = "DRONE DETECTED — LOW CONFIDENCE"
    else:
        status = "CLEAR SKY — NO DRONE"

    dominated_by = (
        f"YOLO dominant class: {best_yolo_class}  "
        f"(drone_conf={drone_conf*100:.1f}%  other_conf={other_conf*100:.1f}%)\n"
    )

    explanation = (
        f"AudioCRNN  P(drone/cls1) : {audio_prob * 100:.1f}%\n"
        f"  all class probs        : {audio_probs_str}\n"
        f"YOLO drone confidence    : {drone_conf * 100:.1f}%\n"
        f"YOLO dominant class      : {best_yolo_class}  "
        f"(non-drone conf = {other_conf * 100:.1f}%)\n"
        f"Hybrid Fusion score      : {fusion_score * 100:.1f}%  "
        f"(threshold 50%)\n"
        f"Decision  →  {'POSITIVE' if fusion_score > 0.5 else 'NEGATIVE'}"
    )

    return (spec_path, annotated,
            audio_prob, drone_conf, fusion_score,
            status, explanation)


TACTICAL_CSS = """
.gradio-container {
    background-color: #0d1117 !important;
    color: #c9d1d9 !important;
    font-family: 'Courier New', Courier, monospace;
}
h1, h2, h3 { color: #58a6ff !important; text-transform: uppercase; letter-spacing: 2px; }
"""

with gr.Blocks(css=TACTICAL_CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Multimodal Drone Detection System")
    gr.Markdown(
        "### AudioCRNN + YOLOv5 Ensemble"
        f"&emsp;|&emsp;Device: **{device}**"
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📥 Surveillance Input")
            video_input = gr.Video(label="Upload video footage")
            btn = gr.Button("🚀 START SCAN", variant="primary", size="lg")
            gr.Markdown(
                "_Models load automatically on first scan. "
                "Supports MP4, AVI, MOV, MKV._"
            )

        with gr.Column(scale=2):
            gr.Markdown("### Sensor Visualization")
            with gr.Tabs():
                with gr.TabItem("🔊 Audio Signature"):
                    spec_output = gr.Image(label="Mel Spectrogram", interactive=False)
                with gr.TabItem("🎥 Visual Recon + YOLO"):
                    gallery_output = gr.Gallery(
                        label="Sampled Frames — YOLO detections",
                        columns=4, rows=2, object_fit="cover",
                    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Modality Scores")
            audio_bar  = gr.Slider(0, 1, label="🔊 AudioCRNN  P(drone)",      interactive=False)
            video_bar  = gr.Slider(0, 1, label="🎥 YOLO  drone confidence",    interactive=False)
            fusion_bar = gr.Slider(0, 1, label="⚡ Hybrid Ensemble  P(drone)", interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("### Decision Center")
            status_output      = gr.Textbox(label="Detection Status",    interactive=False, lines=1)
            explanation_output = gr.Textbox(label="Inference Telemetry", interactive=False, lines=8)

    btn.click(
        fn=analyze_input,
        inputs=[video_input],
        outputs=[
            spec_output, gallery_output,
            audio_bar, video_bar, fusion_bar,
            status_output, explanation_output,
        ],
    )

    gr.Markdown("---")
    gr.Markdown("🔭 *· Drone Detection Research Project*")

if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
