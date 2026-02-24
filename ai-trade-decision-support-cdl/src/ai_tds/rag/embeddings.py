from __future__ import annotations
from openai import OpenAI
from ai_tds.config import settings


def get_openai_client() -> OpenAI:
    if settings.openai_api_key:
        return OpenAI(api_key=settings.openai_api_key)
    return OpenAI()


def embed_texts(texts: list[str]) -> list[list[float]]:
    client = get_openai_client()
    resp = client.embeddings.create(
        model=settings.openai_embedding_model,
        input=texts,
    )
    return [d.embedding for d in resp.data]
