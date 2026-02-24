from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class PredictRequest(BaseModel):
    records: List[Dict[str, float]] = Field(..., description="List of flat feature dicts")


class PredictionOut(BaseModel):
    model: str
    probability: float
    shap_top: List[Dict[str, Any]]
    explanation: Optional[Dict[str, Any]] = None
    retrieved_chunks: Optional[List[Dict[str, Any]]] = None


class PredictResponse(BaseModel):
    results: List[PredictionOut]


class HealthResponse(BaseModel):
    status: str = "ok"
