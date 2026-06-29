"""
Measure how much retrieval quality TurboQuant compression costs you, on
YOUR corpus, before you trust it in production.

Default mode (no --queries given): samples real chunks from your own
corpus as queries and checks how well each bit-width recovers their true
nearest neighbours, ranked by exact uncompressed inner product.

Usage:
    python scripts/eval.py --docs data/
    python scripts/eval.py --docs data/ --bits 2 4 --k 1 5 10 20 --num-queries 100
    python scripts/eval.py --docs data/ --queries my_questions.txt --bits 4
"""

from __future__ import annotations
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.chunking import load_and_chunk_directory
from rag.embeddings import Embedder
from rag.eval import evaluate_bit_width, select_self_retrieval_queries


def main():
    parser = argparse.ArgumentParser(description="Evaluate TurboVec recall@k against exact search.")
    parser.add_argument("--docs", required=True, help="Directory of .txt/.md files to build the corpus from")
    parser.add_argument("--bits", type=int, nargs="+", default=[2, 4], choices=[2, 4], help="Bit widths to compare")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 5, 10], help="k values to evaluate recall@k at")
    parser.add_argument("--num-queries", type=int, default=50, help="Number of self-retrieval queries (ignored if --queries given)")
    parser.add_argument("--queries", default=None, help="Optional file of real questions, one per line, to use as queries instead")
    parser.add_argument("--chunk-size", type=int, default=220)
    parser.add_argument("--overlap", type=int, default=40)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    embedder = Embedder(args.embed_model) if args.embed_model else Embedder()

    print(f"Chunking + embedding documents in '{args.docs}' ...")
    chunks = load_and_chunk_directory(args.docs, chunk_size=args.chunk_size, overlap=args.overlap)
    if not chunks:
        raise SystemExit(f"No .txt/.md files with content found in {args.docs}")
    texts = [c.text for c in chunks]
    corpus_vectors = embedder.embed(texts, is_query=False)
    print(f"Corpus: {len(chunks)} chunks, {embedder.dim}-dim embeddings")

    if args.queries:
        questions = [q.strip() for q in Path(args.queries).read_text(encoding="utf-8").splitlines() if q.strip()]
        if not questions:
            raise SystemExit(f"No questions found in {args.queries}")
        query_vectors = embedder.embed(questions, is_query=True)
        print(f"Queries: {len(questions)} from {args.queries}")
    else:
        query_vectors = select_self_retrieval_queries(corpus_vectors, args.num_queries, seed=args.seed)
        print(f"Queries: {query_vectors.shape[0]} sampled from the corpus itself "
              f"(pass --queries for a real labeled question set)")

    print()
    header = f"{'bits':>4}  {'k':>3}  {'recall@k':>9}  {'compression':>12}  {'index size':>11}  {'build (s)':>10}  {'search (ms/q)':>14}"
    print(header)
    print("-" * len(header))

    with tempfile.TemporaryDirectory() as tmp:
        for bits in args.bits:
            results = evaluate_bit_width(
                corpus_vectors, query_vectors, bits, args.k, str(Path(tmp) / f"eval_{bits}bit.tvim")
            )
            for r in results:
                size_mb = r.index_bytes / (1024 * 1024)
                print(f"{r.bit_width:>4}  {r.k:>3}  {r.recall:>9.3f}  {r.compression_ratio:>10.1f}x  "
                      f"{size_mb:>9.2f}MB  {r.build_seconds:>10.3f}  {r.search_ms_per_query:>14.3f}")

    print(f"\nRaw float32 baseline: {corpus_vectors.nbytes / (1024*1024):.2f}MB for {len(chunks)} chunks")
    print("\nReading the numbers: recall@k close to 1.0 means compression at that bit-width is")
    print("essentially free on your data. If it drops noticeably at 2-bit, stick with 4-bit --")
    print("the compression ratio difference (8x vs 16x) rarely matters as much as recall does.")


if __name__ == "__main__":
    main()
