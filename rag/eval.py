"""
Evaluation harness
-------------------
Answers the question that actually matters before you trust this in
production: "How much retrieval quality am I losing to TurboQuant
compression, on MY corpus, at MY chosen bit-width?"

Methodology: brute-force exact search over the raw float32 embeddings is
the ground truth. For each query we compare TurboVec's compressed top-k
ids against the exact top-k ids and report Recall@k = overlap / k,
averaged across queries.

This isolates the effect of quantization from everything else (chunking
strategy, embedding model choice, prompt quality) -- it answers "did
compression change which chunks come back", not "was this the right
chunk for this question" (that second question needs human-labeled
relevance judgments, which most projects don't have on day one; this
harness needs none).

We compare against exact inner product, not cosine similarity, because
that's what TurboQuant's length-renormalized scoring (paper stage 6)
is approximating -- the per-vector correction scalar folds the original
norm back in, so the compressed score targets the true dot product of
the *unnormalized* vectors, not just direction similarity.
"""

from __future__ import annotations
import os
import time
from dataclasses import dataclass
import numpy as np

from .index_store import TurboVecStore


def exact_topk(query_vectors: np.ndarray, corpus_vectors: np.ndarray, k: int) -> np.ndarray:
    """Brute-force exact nearest neighbours by inner product.
    Returns shape (n_queries, k) of 0-indexed corpus row positions,
    sorted by descending score."""
    scores = query_vectors @ corpus_vectors.T
    k = min(k, corpus_vectors.shape[0])
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-row_scores, axis=1)
    return np.take_along_axis(part, order, axis=1)


def recall_at_k(approx_id_rows: list[np.ndarray], exact_ids: np.ndarray) -> float:
    """Mean fraction of exact top-k ids also present in the approximate top-k."""
    hits, total = 0, 0
    for approx_row, exact_row in zip(approx_id_rows, exact_ids):
        hits += len(set(approx_row.tolist()) & set(exact_row.tolist()))
        total += len(exact_row)
    return hits / total if total else 0.0


@dataclass
class EvalResult:
    bit_width: int
    k: int
    recall: float
    index_bytes: int
    raw_bytes: int
    compression_ratio: float
    build_seconds: float
    search_ms_per_query: float


def evaluate_bit_width(
    corpus_vectors: np.ndarray,
    query_vectors: np.ndarray,
    bit_width: int,
    k_values: list[int],
    tmp_index_path: str,
) -> list[EvalResult]:
    n, dim = corpus_vectors.shape
    ids = np.arange(1, n + 1, dtype=np.uint64)  # 1-indexed external ids

    t0 = time.perf_counter()
    store = TurboVecStore(dim=dim, bit_width=bit_width)
    store.add(corpus_vectors, ids)
    build_seconds = time.perf_counter() - t0

    store.save(tmp_index_path)
    index_bytes = os.path.getsize(tmp_index_path)
    raw_bytes = n * dim * 4  # float32, uncompressed baseline

    results = []
    for k in k_values:
        exact_ids = exact_topk(query_vectors, corpus_vectors, k)

        t0 = time.perf_counter()
        approx_id_rows = []
        for q in query_vectors:
            _, found_ids = store.search(q, k=k)
            approx_id_rows.append(found_ids - 1)  # back to 0-indexed rows
        search_ms_per_query = (time.perf_counter() - t0) / len(query_vectors) * 1000

        results.append(EvalResult(
            bit_width=bit_width,
            k=k,
            recall=recall_at_k(approx_id_rows, exact_ids),
            index_bytes=index_bytes,
            raw_bytes=raw_bytes,
            compression_ratio=raw_bytes / index_bytes if index_bytes else float("nan"),
            build_seconds=build_seconds,
            search_ms_per_query=search_ms_per_query,
        ))
    return results


def select_self_retrieval_queries(corpus_vectors: np.ndarray, num_queries: int, seed: int = 0) -> np.ndarray:
    """Default query set when the user has no labeled eval questions yet:
    sample real in-distribution vectors from the corpus itself. Recall@1
    on this set is a near-trivial sanity check (a vector should rank
    highest against itself), but Recall@k for k>1 genuinely measures
    whether compression preserves fine-grained neighbour ordering --
    correctly recovering the 2nd through kth nearest neighbours requires
    much more precision than just surviving self-retrieval."""
    rng = np.random.RandomState(seed)
    n = corpus_vectors.shape[0]
    idx = rng.choice(n, size=min(num_queries, n), replace=False)
    return corpus_vectors[idx]
