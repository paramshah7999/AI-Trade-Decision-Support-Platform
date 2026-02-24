from __future__ import annotations
import json
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from ai_tds.config import settings
from .prompts import SYSTEM_PROMPT, USER_TEMPLATE
from .embeddings import get_openai_client


def _format_shap(feature_names: list[str], shap_values: list[float], top_n: int = 8) -> list[tuple[str, float]]:
    pairs = list(zip(feature_names, shap_values))
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)
    return [(k, float(v)) for k, v in pairs[:top_n]]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def generate_grounded_explanation(
    prob: float,
    feature_names: list[str],
    shap_values: list[float],
    retrieved_chunks: list[dict],
) -> dict:
    client: OpenAI = get_openai_client()

    shap_pairs = _format_shap(feature_names, shap_values, top_n=10)
    chunks_small = [
        {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "text": c["text"][:800]}
        for c in retrieved_chunks
    ]

    user_msg = USER_TEMPLATE.format(prob=prob, shap_pairs=shap_pairs, chunks=chunks_small)

    resp = client.responses.create(
        model=settings.openai_model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        text={"format": {"type": "json_object"}},
    )

    raw = getattr(resp, "output_text", None)
    if raw is None:
        raw = json.dumps(
            {"summary": "No output_text returned by model.", "key_drivers": [], "context_used": [], "caveats": []}
        )
    return json.loads(raw)
