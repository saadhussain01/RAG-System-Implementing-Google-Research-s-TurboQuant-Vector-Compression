"""
Metadata store + retriever
---------------------------
turbovec only stores compressed vectors keyed by uint64 id -- it has no
concept of "document text". We keep a parallel JSON file mapping
id -> {text, source, chunk_index} and join the two at query time.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .embeddings import Embedder
from .index_store import TurboVecStore


class MetadataStore:
    def __init__(self):
        self._data: dict[str, dict] = {}

    def add(self, doc_id: int, text: str, source: str, chunk_index: int) -> None:
        self._data[str(doc_id)] = {"text": text, "source": source, "chunk_index": chunk_index}

    def get(self, doc_id: int) -> dict:
        return self._data[str(doc_id)]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MetadataStore":
        store = cls()
        store._data = json.loads(Path(path).read_text(encoding="utf-8"))
        return store


class Retriever:
    def __init__(self, embedder: Embedder, vector_store: TurboVecStore, meta_store: MetadataStore):
        self.embedder = embedder
        self.vector_store = vector_store
        self.meta_store = meta_store

    def retrieve(self, query: str, top_k: int = 5, allowlist: np.ndarray | None = None) -> list[dict]:
        q_vec = self.embedder.embed([query], is_query=True)[0]
        scores, ids = self.vector_store.search(q_vec, k=top_k, allowlist=allowlist)

        # turbovec returns exactly min(k, index_size) results -- no padding,
        # no sentinel rows -- so we can iterate scores/ids directly.
        results = []
        for score, doc_id in zip(scores, ids):
            meta = self.meta_store.get(int(doc_id))
            results.append(
                {
                    "id": int(doc_id),
                    "score": float(score),
                    "text": meta["text"],
                    "source": meta["source"],
                    "chunk_index": meta["chunk_index"],
                }
            )
        return results
