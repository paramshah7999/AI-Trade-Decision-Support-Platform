from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class ProbModel(ABC):
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probabilities for class 1, shape (n,)."""

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "ProbModel":
        ...
