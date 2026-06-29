# TurboVec RAG

A retrieval-augmented generation system built on **TurboVec**, the open-source
Rust vector index ([github.com/RyanCodrai/turbovec](https://github.com/RyanCodrai/turbovec))
implementing Google Research / NYU's **TurboQuant** algorithm
([arXiv:2504.19874](https://arxiv.org/abs/2504.19874), ICLR 2026).

Everything in this project is free and runs locally:

| Component   | Tool                                   | Cost      |
|-------------|-----------------------------------------|-----------|
| Embeddings  | `sentence-transformers` (BAAI/bge-base) | Free, local |
| Vector index| `turbovec` (TurboQuant)                 | Free, local |
| LLM         | Ollama (`llama3.2` or any pulled model) | Free, local |

No OpenAI, no API keys, no data leaves your machine.

## Setup

```bash
pip install -r requirements.txt

# Install Ollama (https://ollama.com) and pull a free local model:
ollama pull llama3.2
```

## Usage

### Streamlit UI

```bash
streamlit run app.py
```

Opens a browser UI with three tabs:
- **Build Index** — upload `.txt`/`.md` files or point at a folder, set chunk size/bit-width, build and save an index (or load a previously saved one).
- **Chat** — ask questions against the loaded index; each answer shows its retrieved source chunks with scores.
- **Evaluate** — run the recall@k-vs-exact-search harness on your documents and see results as a table + chart, no terminal needed.

Settings (embedding model, Ollama model, bit-width, top-k) live in the sidebar. The bit-width and embedding model used at build time are remembered automatically (`storage/config.json`), so "Load saved index" can't accidentally mismatch them.

### Command line

```bash
# 1. Ingest documents (a sample doc about TurboQuant itself is in data/)
python scripts/ingest.py --docs data/ --out storage/

# 2. Ask questions
python scripts/query.py --question "How does TurboQuant achieve compression without training?"
```

Drop your own `.txt` / `.md` files into `data/` (or point `--docs` elsewhere)
before ingesting.

### Before you trust it: measure recall on your own data

The paper's recall benchmarks were run on GloVe and OpenAI-dimension
embeddings -- not your corpus. Run this before relying on TurboVec in
production:

```bash
# Self-retrieval sanity check: samples your own chunks as queries,
# compares TurboVec's compressed top-k against exact brute-force search
python scripts/eval.py --docs data/

# Compare bit-widths explicitly, more k values
python scripts/eval.py --docs data/ --bits 2 4 --k 1 5 10 20 --num-queries 100

# Use real labeled questions instead of self-retrieval (one per line)
python scripts/eval.py --docs data/ --queries my_questions.txt --bits 4
```

This reports Recall@k against exact (uncompressed) search, actual
on-disk compression ratio, build time, and per-query search latency --
for each bit-width, on your actual documents. If recall holds up near
1.0, compression is free on your data. If it drops noticeably at 2-bit,
stay on 4-bit -- the extra compression rarely outweighs the recall loss.

### Tuning

```bash
# 2-bit = ~16x compression (more lossy)   |   4-bit = ~8x compression (default, better recall)
python scripts/ingest.py --docs data/ --out storage/ --bits 2

# Bigger/smaller retrieval window, custom chunk size
python scripts/query.py --question "..." --top-k 8
python scripts/ingest.py --docs data/ --out storage/ --chunk-size 300 --overlap 60
```

## Project layout

```
app.py            -- Streamlit UI: build/load index, chat, run evaluation
rag/
  chunking.py     -- overlapping word-window chunking (pre-processing, not in the paper)
  embeddings.py   -- local sentence-transformers embedder
  index_store.py  -- TurboVec wrapper, with each call annotated to the paper's stages
  retriever.py    -- joins TurboVec search results back to chunk text/metadata
  generator.py    -- local LLM (Ollama) generation, grounded-only prompting
  pipeline.py      -- RAGPipeline: ingest_directory() / save() / load() / ask()
  eval.py         -- recall@k vs exact search, per bit-width, on your own corpus
scripts/
  ingest.py       -- CLI: build an index from a folder of documents
  query.py        -- CLI: ask a question against a saved index
  eval.py         -- CLI: measure recall@k / compression / latency on your corpus
data/             -- drop your documents here
storage/          -- index.tvim + meta.json land here after ingest
```

## How TurboQuant compresses your vectors (paper -> code)

`rag/index_store.py` documents this stage-by-stage, but in short, every
`vector_store.add()` call internally runs:

1. **Normalize** -- strip each vector's length, keep only its direction.
2. **Random rotation** -- multiply by a fixed random orthogonal matrix. This
   is *why* the algorithm is "data-oblivious": after rotation, every
   coordinate provably follows a known Beta -> Gaussian distribution,
   regardless of your actual embeddings. No data-dependent codebook is ever
   fit, so there's no training step and no rebuild as your corpus grows.
3. **Per-coordinate calibration (TQ+)** -- corrects for finite-dimension
   drift from the asymptotic Beta assumption, frozen after the first batch.
4. **Lloyd-Max scalar quantization** -- analytically optimal bucket
   boundaries for the *known* distribution (4 buckets at 2-bit, 16 at 4-bit).
5. **Bit-packing** -- buckets packed into bytes. A 1536-dim embedding goes
   from 6,144 bytes (fp32) to 384 bytes (2-bit) -- 16x smaller.
6. **Length-renormalized scoring** -- a per-vector correction scalar removes
   the systematic underestimation bias that scalar quantization introduces
   into inner-product search, at zero extra query-time cost.

Search itself never decompresses the database: your query is rotated into
the same space once, then scored directly against the packed codebook
using SIMD (NEON/AVX-512) lookup tables.

**One honest caveat:** the original paper proposes a 1-bit QJL sketch for
step 6's bias correction. The `turbovec` library's authors instead adapted
a length-renormalization technique from a different paper (RaBitQ,
SIGMOD 2024) to solve the same problem -- this is a documented, deliberate
implementation choice, not a deviation you need to worry about, but worth
knowing if you go reading the original paper side-by-side with the code.

## Swapping components

- **Different embedding model**: pass `embed_model="..."` to `RAGPipeline`
  or `--embed-model` to the CLI scripts. Must use the *same* model for
  ingest and query.
- **Different LLM**: `ollama pull <model>`, then `llm_model="<model>"` /
  `--llm-model`.
- **Hybrid filtered search**: `Retriever.retrieve(query, allowlist=ids)`
  restricts results to a candidate id set (e.g. from a SQL `WHERE` clause
  or a BM25 pass) -- filtering happens inside TurboVec's SIMD kernel, not
  as a post-filter, so it stays cheap even at scale.
