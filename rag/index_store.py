"""
Index store
-----------
Thin wrapper around turbovec.IdMapIndex.

What turbovec does internally when you call .add_with_ids() / .search()
(this is the actual TurboQuant pipeline from arXiv:2504.19874, as
implemented by the library -- see its README "How it works" section):

  1. Normalize    -- each vector's norm is stripped and stored as one float;
                      what remains is a unit direction on the hypersphere.
  2. Random rotation -- every vector is multiplied by the same fixed random
                      orthogonal matrix. This is the core trick: after
                      rotation, each coordinate independently follows a
                      Beta distribution -> Gaussian N(0, 1/d) as d grows,
                      REGARDLESS of what your data looks like. This is what
                      "data-oblivious" means -- no codebook is fit to your
                      data, so there's no training pass and no rebuild when
                      the corpus grows.
  3. Per-coordinate calibration (TQ+) -- fits a shift/scale per coordinate
                      from the first batch added, correcting for the fact
                      that the Beta-distribution assumption is asymptotic
                      and drifts at finite dimensions (especially low-dim
                      embeddings). Frozen after first add.
  4. Lloyd-Max scalar quantization -- since the post-rotation distribution
                      is known, optimal bucket boundaries/centroids can be
                      computed analytically (not from data) to minimize MSE.
                      bit_width=2 -> 4 buckets/coord, bit_width=4 -> 16.
  5. Bit-packing -- buckets become small ints, packed tightly. A 1536-dim
                      vector: 6144 bytes (fp32) -> 384 bytes (2-bit), 16x.
  6. Length-renormalized scoring -- scalar quantization systematically
                      UNDERESTIMATES inner products. A per-vector correction
                      scalar is computed once at encode time and folded into
                      scoring at zero extra query cost, turning the estimator
                      unbiased. (Note: the original paper proposes a 1-bit
                      QJL sketch for this; turbovec's authors instead adapt
                      RaBitQ's length-renormalization trick for the same
                      purpose -- a deliberate, documented implementation
                      choice, not a paper bug.)

Search itself never decompresses the database: the query is rotated into
the same domain once, then scored directly against packed codebook values
using SIMD (NEON / AVX-512BW) lookup tables.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from turbovec import IdMapIndex


class TurboVecStore:
    def __init__(self, dim: int, bit_width: int = 4):
        """bit_width: 2 -> ~16x compression, 4 -> ~8x compression (better recall).
        Use 4 unless you're memory-constrained at large scale."""
        if bit_width not in (2, 4):
            raise ValueError("bit_width must be 2 or 4")
        self.dim = dim
        self.bit_width = bit_width
        self.index = IdMapIndex(dim=dim, bit_width=bit_width)

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """vectors: float32 (n, dim). ids: uint64 (n,) -- stable external ids
        that survive deletes (turbovec docs)."""
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)
        if ids.dtype != np.uint64:
            ids = ids.astype(np.uint64)
        self.index.add_with_ids(vectors, ids)

    def search(self, query_vector: np.ndarray, k: int = 5, allowlist: np.ndarray | None = None):
        """Returns (scores, ids) for the top-k nearest neighbours.
        Pass `allowlist` (uint64 array of permitted ids) for hybrid /
        filtered retrieval -- e.g. restrict to a tenant, a date range, or a
        BM25 candidate set computed upstream. Filtering happens inside the
        SIMD kernel, not as a post-filter, so it's cheap even at scale."""
        q = query_vector.astype(np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if allowlist is not None:
            scores, ids = self.index.search(q, k=k, allowlist=allowlist.astype(np.uint64))
        else:
            scores, ids = self.index.search(q, k=k)
        return scores[0], ids[0]

    def remove(self, doc_id: int) -> None:
        self.index.remove(np.uint64(doc_id))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.index.write(str(path))

    @classmethod
    def load(cls, path: str | Path, dim: int, bit_width: int = 4) -> "TurboVecStore":
        store = cls.__new__(cls)
        store.dim = dim
        store.bit_width = bit_width
        store.index = IdMapIndex.load(str(path))
        return store
