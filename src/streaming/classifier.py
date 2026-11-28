"""
classifier.py
Classifier interface and PyTorch CNN1DBinaryDS wrapper for streaming pipeline.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

import numpy as np
import torch

from src.models.cnn1d_binary_ds import CNN1DBinaryDS


class BeatClassifier(ABC):
    @abstractmethod
    def predict_logits(self, windows: np.ndarray) -> np.ndarray:
        """Predict raw logits of shape (N, num_classes) for windows of shape (N, L)."""


class TorchBinaryClassifier(BeatClassifier):
    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        variant: str = "B",
        num_classes: int = 2,
        device: str = "cpu",
        batch_size: int = 512,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

        self.model = CNN1DBinaryDS(variant=variant, num_classes=num_classes)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict_logits(self, windows: np.ndarray) -> np.ndarray:
        if len(windows) == 0:
            return np.empty((0, 2), dtype=np.float32)
        outs = []
        with torch.no_grad():
            for i in range(0, len(windows), self.batch_size):
                xb = torch.from_numpy(np.asarray(windows[i : i + self.batch_size], dtype=np.float32))
                if xb.ndim == 2:
                    xb = xb.unsqueeze(1)
                xb = xb.to(self.device)
                logits = self.model(xb).cpu().numpy()
                outs.append(logits)
        return np.concatenate(outs, axis=0).astype(np.float32)

    def predict_probs(self, windows: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(windows)
        if len(logits) == 0:
            return np.empty((0,), dtype=np.float32)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l[:, 1] / np.sum(exp_l, axis=1)
        return probs.astype(np.float32)
