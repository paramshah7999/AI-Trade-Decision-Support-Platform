from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from .xgb_model import XGBProbModel
from .torch_model import TorchProbModel
from .base import ProbModel


@dataclass(frozen=True)
class ModelArtifacts:
    preprocessor_path: str
    xgb_path: str
    torch_path: str

    def ensure(self) -> None:
        for p in [self.preprocessor_path, self.xgb_path, self.torch_path]:
            if not Path(p).exists():
                raise FileNotFoundError(f"Missing artifact: {p}")


def load_models(art: ModelArtifacts) -> tuple[ProbModel, ProbModel]:
    xgb = XGBProbModel.load(art.xgb_path)
    torchm = TorchProbModel.load(art.torch_path)
    return xgb, torchm
