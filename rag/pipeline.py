"""
Pipeline
--------
Wires together: chunking -> embedding -> TurboVec indexing -> retrieval ->
local LLM generation. This is the only file you need to touch to use the
system end to end.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

from .chunking import load_and_chunk_directory
from .embeddings import Embedder, DEFAULT_MODEL as DEFAULT_EMBED_MODEL
from .index_store import TurboVecStore
from .retriever import MetadataStore, Retriever
from .generator import Generator, DEFAULT_MODEL as DEFAULT_LLM_MODEL


class RAGPipeline:
    def __init__(
        self,
        embed_model: str = DEFAULT_EMBED_MODEL,
        llm_model: str = DEFAULT_LLM_MODEL,
        bit_width: int = 4,
    ):
        self.embedder = Embedder(embed_model)
        self.bit_width = bit_width
        self.vector_store: TurboVecStore | None = None
        self.meta_store = MetadataStore()
        self.generator = Generator(llm_model)
        self.retriever: Retriever | None = None

    # ---------- ingest ----------

    def ingest_directory(self, directory: str | Path, chunk_size: int = 220, overlap: int = 40) -> int:
        chunks = load_and_chunk_directory(directory, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError(f"No .txt/.md files with content found in {directory}")

        texts = [c.text for c in chunks]
        vectors = self.embedder.embed(texts, is_query=False)

        self.vector_store = TurboVecStore(dim=self.embedder.dim, bit_width=self.bit_width)
        ids = np.arange(1, len(chunks) + 1, dtype=np.uint64)
        self.vector_store.add(vectors, ids)

        for doc_id, chunk in zip(ids, chunks):
            self.meta_store.add(int(doc_id), chunk.text, chunk.source, chunk.chunk_index)

        self.retriever = Retriever(self.embedder, self.vector_store, self.meta_store)
        return len(chunks)

    # ---------- persistence ----------

    def save(self, index_path: str | Path, meta_path: str | Path) -> None:
        if self.vector_store is None:
            raise RuntimeError("Nothing to save -- call ingest_directory() first.")
        self.vector_store.save(index_path)
        self.meta_store.save(meta_path)

    def load(self, index_path: str | Path, meta_path: str | Path) -> None:
        self.vector_store = TurboVecStore.load(index_path, dim=self.embedder.dim, bit_width=self.bit_width)
        self.meta_store = MetadataStore.load(meta_path)
        self.retriever = Retriever(self.embedder, self.vector_store, self.meta_store)

    # ---------- query ----------

    def ask(self, question: str, top_k: int = 5) -> dict:
        if self.retriever is None:
            raise RuntimeError("No index loaded -- call ingest_directory() or load() first.")
        chunks = self.retriever.retrieve(question, top_k=top_k)
        answer = self.generator.generate(question, chunks)
        return {"answer": answer, "sources": chunks}
