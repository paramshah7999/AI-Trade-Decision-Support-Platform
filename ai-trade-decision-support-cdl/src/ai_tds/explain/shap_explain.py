from __future__ import annotations
import numpy as np
import shap
from dataclasses import dataclass


@dataclass
class ShapResult:
    feature_names: list[str]
    shap_values: list[float]  # one record only
    base_value: float


def explain_xgb_tree(model, X_row: np.ndarray, feature_names: list[str]) -> ShapResult:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_row)
    base = explainer.expected_value
    base_value = float(base) if np.isscalar(base) else float(base[0])
    return ShapResult(
        feature_names=feature_names,
        shap_values=[float(v) for v in sv[0]],
        base_value=base_value,
    )
