"""
Ingest a directory of .txt / .md documents into a TurboVec-backed index.

Usage:
    python scripts/ingest.py --docs data/ --out storage/
    python scripts/ingest.py --docs data/ --out storage/ --bits 2 --chunk-size 256
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into a TurboVec RAG index.")
    parser.add_argument("--docs", required=True, help="Directory of .txt/.md files to ingest")
    parser.add_argument("--out", default="storage", help="Output directory for index + metadata")
    parser.add_argument("--bits", type=int, default=4, choices=[2, 4], help="TurboQuant bit width")
    parser.add_argument("--chunk-size", type=int, default=220, help="Chunk size in words")
    parser.add_argument("--overlap", type=int, default=40, help="Chunk overlap in words")
    parser.add_argument("--embed-model", default=None, help="Override sentence-transformers model")
    args = parser.parse_args()

    kwargs = {"bit_width": args.bits}
    if args.embed_model:
        kwargs["embed_model"] = args.embed_model

    pipeline = RAGPipeline(**kwargs)

    print(f"Chunking + embedding documents in '{args.docs}' ...")
    n_chunks = pipeline.ingest_directory(args.docs, chunk_size=args.chunk_size, overlap=args.overlap)
    print(f"Indexed {n_chunks} chunks at {args.bits}-bit compression "
          f"({pipeline.embedder.dim}-dim embeddings).")

    out_dir = Path(args.out)
    index_path = out_dir / "index.tvim"
    meta_path = out_dir / "meta.json"
    pipeline.save(index_path, meta_path)
    print(f"Saved index -> {index_path}")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
