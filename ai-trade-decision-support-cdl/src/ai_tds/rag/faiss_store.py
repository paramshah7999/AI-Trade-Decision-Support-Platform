from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import faiss
import numpy as np


@dataclass
class ChunkMeta:
    chunk_id: str
    doc_id: str
    text: str


class FaissChunkStore:
    def __init__(self, index: faiss.Index, metas: list[ChunkMeta]):
        self.index = index
        self.metas = metas

    @staticmethod
    def build(embeddings: list[list[float]], metas: list[ChunkMeta]) -> "FaissChunkStore":
        if len(embeddings) == 0:
            # default dim for OpenAI embeddings; not used if empty
            dim = 1536
            index = faiss.IndexFlatIP(dim)
            return FaissChunkStore(index=index, metas=[])
        vecs = np.array(embeddings, dtype="float32")
        dim = vecs.shape[1]
        faiss.normalize_L2(vecs)
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
        return FaissChunkStore(index=index, metas=metas)

    def save(self, index_path: str, meta_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump([m.__dict__ for m in self.metas], f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(index_path: str, meta_path: str) -> "FaissChunkStore":
        index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        metas = [ChunkMeta(**r) for r in raw]
        return FaissChunkStore(index=index, metas=metas)

    def search(self, query_emb: list[float], top_k: int = 5) -> list[ChunkMeta]:
        if len(self.metas) == 0:
            return []
        q = np.array([query_emb], dtype="float32")
        faiss.normalize_L2(q)
        _, idxs = self.index.search(q, top_k)
        hits = []
        for i in idxs[0].tolist():
            if 0 <= i < len(self.metas):
                hits.append(self.metas[i])
        return hits
