"""
Ask a question against a previously built TurboVec RAG index.

Usage:
    python scripts/query.py --question "How does TurboQuant compress vectors?"
    python scripts/query.py --question "..." --index storage/ --top-k 8 --llm-model qwen/qwen3.6-27b

Requires a free Groq API key set as the GROQ_API_KEY environment variable
(or in a .env file): https://console.groq.com/keys
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Query a TurboVec RAG index.")
    parser.add_argument("--question", required=True, help="Question to ask")
    parser.add_argument("--index", default="storage", help="Directory containing index.tvim + meta.json")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--bits", type=int, default=4, choices=[2, 4], help="Must match the bit width used at ingest time")
    parser.add_argument("--embed-model", default=None, help="Must match the model used at ingest time")
    parser.add_argument("--llm-model", default=None, help="Override the Groq model (default: qwen/qwen3.6-27b)")
    args = parser.parse_args()

    kwargs = {"bit_width": args.bits}
    if args.embed_model:
        kwargs["embed_model"] = args.embed_model
    if args.llm_model:
        kwargs["llm_model"] = args.llm_model

    pipeline = RAGPipeline(**kwargs)

    index_dir = Path(args.index)
    pipeline.load(index_dir / "index.tvim", index_dir / "meta.json")

    result = pipeline.ask(args.question, top_k=args.top_k)

    print("\n=== ANSWER ===")
    print(result["answer"])
    print("\n=== SOURCES ===")
    for s in result["sources"]:
        preview = s["text"][:100].replace("\n", " ")
        print(f"[{s['id']}] score={s['score']:.3f}  {s['source']} (chunk {s['chunk_index']})  \"{preview}...\"")


if __name__ == "__main__":
    main()