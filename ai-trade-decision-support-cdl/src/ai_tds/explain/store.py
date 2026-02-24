from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
from typing import Any, Dict


@dataclass
class PredictionBundle:
    model_name: str
    probability: float
    shap: Dict[str, Any]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")
