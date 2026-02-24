from __future__ import annotations
from pathlib import Path
import re


def read_text_files(dir_path: str) -> list[tuple[str, str]]:
    """Return list of (doc_id, text)."""
    p = Path(dir_path)
    if not p.exists():
        return []
    items: list[tuple[str, str]] = []
    for fp in sorted(p.rglob("*")):
        if fp.is_dir():
            continue
        if fp.suffix.lower() not in {".txt", ".md", ".html"}:
            continue
        doc_id = fp.relative_to(p).as_posix()
        text = fp.read_text(encoding="utf-8", errors="ignore")
        items.append((doc_id, text))
    return items


def simple_chunk(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    i = 0
    while i < len(text):
        j = min(len(text), i + chunk_size)
        chunks.append(text[i:j])
        if j == len(text):
            break
        i = max(0, j - overlap)
    return chunks
