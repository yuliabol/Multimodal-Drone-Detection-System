"""
Middle Fusion — fusion at the feature level.

    audio_emb (128d) ──┐
                        ├─ cat(256d) → Linear(256→128) → ReLU → Dropout(0.5)
    video_emb (128d) ──┘            → Linear(128→64)  → ReLU → Dropout(0.5)
                                    → Linear(64→num_classes)

Only the fusion head is learning; the encoders are frozen.
"""

import torch
import torch.nn as nn


class MiddleFusion(nn.Module):
    """Fusion head"""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, audio_emb: torch.Tensor, video_emb: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([audio_emb, video_emb], dim=1))


class MiddleFusionSystem(nn.Module):
    """
    Full middle fusion system:
        PretrainedAudioEncoder (frozen)
        + YOLOv5VideoEncoder (frozen)
        + MiddleFusion head (training)
    """

    def __init__(
        self,
        audio_encoder,
        video_encoder,
        embedding_dim: int = 128,
        num_classes: int = 2,
    ):
        super().__init__()
        self.audio_encoder = audio_encoder
        self.video_encoder = video_encoder
        self.fusion = MiddleFusion(embedding_dim, num_classes)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: (B, 1, 40, 44)
            video: (B, n_frames, 3, H, W)
        Returns:
            logits: (B, num_classes)
        """
        a_emb = self.audio_encoder.get_embedding(audio)
        v_emb = self.video_encoder(video)
        return self.fusion(a_emb, v_emb)

    def predict(self, audio: torch.Tensor, video: torch.Tensor) -> tuple:
        with torch.no_grad():
            logits = self.forward(audio, video)
            probs = torch.softmax(logits, dim=1)
        return probs.argmax(dim=1), probs