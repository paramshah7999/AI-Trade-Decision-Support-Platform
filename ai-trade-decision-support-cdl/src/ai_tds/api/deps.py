from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from ai_tds.config import settings
from ai_tds.data.preprocessing import Preprocessor
from ai_tds.models.registry import ModelArtifacts, load_models


@lru_cache(maxsize=1)
def get_preprocessor() -> Preprocessor:
    path = Path(settings.artifact_dir) / "preprocessor.joblib"
    return Preprocessor.load(str(path))


@lru_cache(maxsize=1)
def get_models():
    art = ModelArtifacts(
        preprocessor_path=str(Path(settings.artifact_dir) / "preprocessor.joblib"),
        xgb_path=str(Path(settings.artifact_dir) / "xgb_model.joblib"),
        torch_path=str(Path(settings.artifact_dir) / "torch_model.joblib"),
    )
    art.ensure()
    return load_models(art)
