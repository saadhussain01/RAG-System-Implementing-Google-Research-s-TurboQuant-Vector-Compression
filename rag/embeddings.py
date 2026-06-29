"""
Embeddings
----------
Fully local, fully free. No API key, no OpenAI, no per-call cost.
BAAI/bge-base-en-v1.5 runs on CPU fine for a few thousand chunks; swap
EMBED_MODEL for "all-MiniLM-L6-v2" (384-dim) if you want something lighter,
or any other sentence-transformers model -- TurboVec's index is dimension-
agnostic, you just pass `dim=` to match whatever you pick.
"""

from __future__ import annotations
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-base-en-v1.5"  # 768-dim, free, local, no key needed


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_embedding_dimension()

    def embed(self, texts: list[str], is_query: bool = False, batch_size: int = 32) -> np.ndarray:
        """Returns float32 array, shape (len(texts), dim).

        bge-style models recommend prefixing *queries* (not documents) with
        an instruction for retrieval -- improves recall noticeably and costs
        nothing extra.
        """
        if is_query and "bge" in self.model_name.lower():
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]

        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,  # TurboQuant normalizes internally (paper step 1)
        )
        return vecs.astype(np.float32)
