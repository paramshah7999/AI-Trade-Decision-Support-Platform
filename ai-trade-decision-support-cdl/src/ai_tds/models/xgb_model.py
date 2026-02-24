from __future__ import annotations
import numpy as np
import joblib
from xgboost import XGBClassifier
from .base import ProbModel


class XGBProbModel(ProbModel):
    def __init__(self, model: XGBClassifier):
        self.model = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict_proba(X)
        return proba[:, 1]

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str) -> "XGBProbModel":
        model = joblib.load(path)
        return cls(model=model)
