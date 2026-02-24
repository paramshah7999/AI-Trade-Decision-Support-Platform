from __future__ import annotations
from fastapi import APIRouter
import pandas as pd
import numpy as np

from ai_tds.config import settings
from ai_tds.api.schemas import PredictRequest, PredictResponse, PredictionOut, HealthResponse
from ai_tds.api.deps import get_preprocessor, get_models
from ai_tds.explain.shap_explain import explain_xgb_tree
from ai_tds.rag.retriever import retrieve_context
from ai_tds.rag.llm_explainer import generate_grounded_explanation


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    pre = get_preprocessor()
    xgb_model, torch_model = get_models()

    df = pd.DataFrame(req.records)
    # ensure all expected columns exist
    for c in pre.feature_cols:
        if c not in df.columns:
            df[c] = np.nan

    X = pre.transform(df)

    # Separate model probabilities
    p_xgb = xgb_model.predict_proba(X)
    p_torch = torch_model.predict_proba(X)

    # Final probability (soft-vote ensemble)
    p_final = 0.5 * p_xgb + 0.5 * p_torch

    results = []
    for i in range(len(df)):
        prob = float(p_final[i])

        # SHAP explanation using XGBoost (stable for tabular/tree models)
        shap_res = explain_xgb_tree(getattr(xgb_model, "model"), X[i : i + 1], pre.feature_cols)

        pairs = list(zip(shap_res.feature_names, shap_res.shap_values))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        shap_top = [{"feature": k, "value": float(v)} for k, v in pairs[:8]]

        explanation = None
        retrieved = None

        if settings.enable_llm:
            # Build a lightweight retrieval query from top SHAP drivers
            driver_str = ", ".join([f"{k}:{v:.3f}" for k, v in pairs[:5]])
            query = f"CDL prop context: {driver_str}. Explain how these features relate to hit/miss."
            retrieved = retrieve_context(query, top_k=settings.top_k_context)

            explanation = generate_grounded_explanation(
                prob=prob,
                feature_names=shap_res.feature_names,
                shap_values=shap_res.shap_values,
                retrieved_chunks=retrieved,
            )

        results.append(
            PredictionOut(
                model="ensemble(xgb,torch)",
                probability=prob,
                shap_top=shap_top,
                explanation=explanation,
                retrieved_chunks=retrieved,
            )
        )

    return PredictResponse(results=results)
