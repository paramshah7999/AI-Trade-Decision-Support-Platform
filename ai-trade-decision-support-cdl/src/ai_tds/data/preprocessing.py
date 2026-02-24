from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib


@dataclass
class Preprocessor:
    feature_cols: list[str]
    pipeline: Pipeline

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.transform(df[self.feature_cols])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.fit_transform(df[self.feature_cols])

    def save(self, path: str) -> None:
        joblib.dump({"feature_cols": self.feature_cols, "pipeline": self.pipeline}, path)

    @staticmethod
    def load(path: str) -> "Preprocessor":
        obj = joblib.load(path)
        return Preprocessor(feature_cols=obj["feature_cols"], pipeline=obj["pipeline"])


def build_preprocessor(feature_cols: list[str]) -> Preprocessor:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ct = ColumnTransformer(
        transformers=[("num", numeric, feature_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline(steps=[("ct", ct)])
    return Preprocessor(feature_cols=feature_cols, pipeline=pipeline)
