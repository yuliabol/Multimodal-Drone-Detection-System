"""
CRNN model for audio classification.

Architecture::
    Input: (B, 1, 40, 44)  — MFCC matrix
    → Conv2d(1→8, k=5) → ReLU → MaxPool(5, stride=2) → BatchNorm
    → reshape for LSTM: (B, 20, 8*18)
    → LSTM(input=144, hidden=16, batch_first=True)
    → Flatten → Linear(16*20→32) → ReLU → Dropout(0.3) → Linear(32→num_classes)

Two usage modes:
1. Classifier (num_classes=2): training as a standalone model
2. Encoder for fusion: returns embedding after LSTM
"""

import torch
import torch.nn as nn


class AudioCRNN(nn.Module):
    """
    CRNN model for audio classification.

    Can work as:
        - full classifier (forward → logits)
        - encoder for fusion (get_embedding → vector after LSTM)
    """

    def __init__(self, num_classes: int = 2):
        """
        Args:
            num_classes: 2 (drone / not_drone)
        """
        super().__init__()

        # CNN block
        # Input: (B, 1, 40, 44)
        # After Conv2d(k=5, pad=2): (B, 8, 40, 44)
        # After MaxPool(5, stride=2): (B, 8, 18, 20)
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(5, stride=2),
            nn.BatchNorm2d(8),
        )

        # LSTM
        # After CNN: (B, 8, 18, 20)
        # Reshape → (B, time=20, features=8*18=144)
        self.lstm_input_size = 8 * 18   # 144

        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=16,
            batch_first=True,
        )

        # Classifier
        # LSTM output: (B, 20, 16) → Flatten → (B, 320)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 20, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

        # Projection for fusion embedding
        # Separate layer to get compact embedding
        self.embedding_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 20, 128),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass for training classifier.

        Args:
            x: (B, 1, 40, 44)  — MFCC tensor
        Returns:
            logits: (B, num_classes)
        """
        x = self.conv_block(x)              # (B, 8, 18, 20)

        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2)          # (B, 20, 8, 18)
        x = x.reshape(B, W, C * H)         # (B, 20, 144)

        lstm_out, _ = self.lstm(x)          # (B, 20, 16)

        logits = self.classifier(lstm_out)  # (B, num_classes)
        return logits

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return embedding vector for fusion (128-dim).

        Args:
            x: (B, 1, 40, 44)
        Returns:
            embedding: (B, 128)
        """
        x = self.conv_block(x)              # (B, 8, 18, 20)

        B, C, H, W = x.shape
        x = x.permute(0, 3, 1, 2)          # (B, 20, 8, 18)
        x = x.reshape(B, W, C * H)         # (B, 20, 144)

        lstm_out, _ = self.lstm(x)          # (B, 20, 16)

        embedding = self.embedding_proj(lstm_out)  # (B, 128)
        return embedding

    def get_drone_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return probability of class 'drone' (idx 1).

        Args:
            x: (B, 1, 40, 44)
        Returns:
            prob: (B,)
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        # Assuming binary classification: [not_drone, drone]
        return probs[:, 1]


def build_audio_model(num_classes: int = 2) -> AudioCRNN:
    """Create and return AudioCRNN model"""
    return AudioCRNN(num_classes=num_classes)


def load_audio_encoder(
    checkpoint_path: str,
    device,
    num_classes: int = 2,
) -> AudioCRNN:
    """
    Load pre-trained AudioCRNN for fusion.

    Loads weights and freezes them — only the fusion head is trained.

    Args:
        checkpoint_path: path to .pth file (saved by train_audio.py)
        device: torch.device
        num_classes: number of classes (2 for binary)

    Returns:
        model with frozen weights (in eval mode)
    """
    model = AudioCRNN(num_classes=num_classes)
    state = torch.load(checkpoint_path, map_location=device)

    # support for both save formats: only weights or full checkpoint
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    # freeze all weights
    for param in model.parameters():
        param.requires_grad = False

    model.eval()
    model = model.to(device)

    print(f"[Audio] Loaded encoder from {checkpoint_path} (frozen)")
    return model