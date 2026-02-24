from __future__ import annotations
from pathlib import Path
from ai_tds.config import settings
from .faiss_store import FaissChunkStore
from .embeddings import embed_texts


def retrieve_context(query: str, top_k: int | None = None) -> list[dict]:
    top_k = top_k or settings.top_k_context
    if not Path(settings.faiss_index_path).exists() or not Path(settings.faiss_meta_path).exists():
        return []
    store = FaissChunkStore.load(settings.faiss_index_path, settings.faiss_meta_path)
    q_emb = embed_texts([query])[0]
    hits = store.search(q_emb, top_k=top_k)
    return [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "text": h.text} for h in hits]
