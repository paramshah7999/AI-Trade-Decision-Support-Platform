from __future__ import annotations
from ai_tds.config import settings
from ai_tds.rag.chunking import read_text_files, simple_chunk
from ai_tds.rag.embeddings import embed_texts
from ai_tds.rag.faiss_store import FaissChunkStore, ChunkMeta


def main():
    docs = read_text_files(settings.rag_corpus_dir)
    metas: list[ChunkMeta] = []
    texts: list[str] = []

    for doc_id, text in docs:
        chunks = simple_chunk(text)
        for i, ch in enumerate(chunks):
            chunk_id = f"{doc_id}::chunk_{i:04d}"
            metas.append(ChunkMeta(chunk_id=chunk_id, doc_id=doc_id, text=ch))
            texts.append(ch)

    embs = embed_texts(texts) if texts else []
    store = FaissChunkStore.build(embeddings=embs, metas=metas)
    store.save(settings.faiss_index_path, settings.faiss_meta_path)

    print(f"Built FAISS index with {len(texts)} chunks")
    print(f"Index: {settings.faiss_index_path}")
    print(f"Meta : {settings.faiss_meta_path}")


if __name__ == "__main__":
    main()
