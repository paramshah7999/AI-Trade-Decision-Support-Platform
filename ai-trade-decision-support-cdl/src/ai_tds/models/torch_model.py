from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import joblib
from .base import ProbModel


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TorchProbModel(ProbModel):
    def __init__(self, model: nn.Module, device: str = "cpu"):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    @torch.inference_mode()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = torch.tensor(X, dtype=torch.float32, device=self.device)
        logits = self.model(x).squeeze(-1)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        return probs

    def save(self, path: str) -> None:
        payload = {
            "state_dict": self.model.state_dict(),
            "device": "cpu",
            "in_dim": self.model.net[0].in_features,  # type: ignore[attr-defined]
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str) -> "TorchProbModel":
        payload = joblib.load(path)
        in_dim = int(payload["in_dim"])
        model = MLP(in_dim=in_dim)
        model.load_state_dict(payload["state_dict"])
        return cls(model=model, device="cpu")
