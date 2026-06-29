"""
Streamlit interface for the TurboVec RAG project.

Run with:
    streamlit run app.py

Three tabs:
  - Build Index: upload files or point at a folder, build/save a TurboVec
    index, or load a previously saved one.
  - Chat: ask questions against the loaded index, grounded answers from a
    Groq-hosted model, with retrieved sources shown per answer.
  - Evaluate: run the recall@k-vs-exact-search harness from rag/eval.py
    on your own documents, right from the browser.
"""

from __future__ import annotations
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag.chunking import load_and_chunk_directory
from rag.embeddings import Embedder, DEFAULT_MODEL as DEFAULT_EMBED_MODEL
from rag.index_store import TurboVecStore
from rag.retriever import MetadataStore, Retriever
from rag.generator import Generator, DEFAULT_MODEL as DEFAULT_LLM_MODEL
from rag.eval import evaluate_bit_width, select_self_retrieval_queries

st.set_page_config(page_title="TurboVec RAG", page_icon="🧠", layout="wide")

STORAGE_DIR = Path("storage")
INDEX_PATH = STORAGE_DIR / "index.tvim"
META_PATH = STORAGE_DIR / "meta.json"
CONFIG_PATH = STORAGE_DIR / "config.json"  # remembers dim/bit_width/embed_model so Load can't mismatch


@st.cache_resource(show_spinner="Loading embedding model (first run only, downloads from Hugging Face)...")
def get_embedder(model_name: str) -> Embedder:
    return Embedder(model_name)


def get_generator(model_name: str, api_key: str | None) -> Generator:
    return Generator(model_name, api_key=api_key or None)


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['id']}]** `{s['source']}` (chunk {s['chunk_index']}) — score {s['score']:.3f}")
            preview = s["text"][:300] + ("..." if len(s["text"]) > 300 else "")
            st.caption(preview)


# ---------- session state ----------
defaults = {"messages": [], "pipeline_loaded": False, "retriever": None, "index_meta": {}}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    embed_model = st.text_input(
        "Embedding model", value=DEFAULT_EMBED_MODEL,
        help="Any sentence-transformers model name. Must match the model used to build the loaded index.",
    )
    llm_model = st.text_input(
        "Groq model", value=DEFAULT_LLM_MODEL,
        help="Free Groq-hosted model id, e.g. qwen/qwen3.6-27b. See console.groq.com/docs/models",
    )
    groq_api_key = st.text_input(
        "Groq API key", type="password",
        help="Free key from console.groq.com/keys. Leave blank to use GROQ_API_KEY env var / .env file.",
    )
    bit_width = st.selectbox(
        "TurboQuant bit width", [4, 2], index=0,
        help="4-bit ≈ 8x compression, best recall. 2-bit ≈ 16x, more lossy. Used only when building a new index.",
    )
    top_k = st.slider("Chunks retrieved per question", 1, 20, 5)

    st.divider()
    if st.session_state.pipeline_loaded:
        meta = st.session_state.index_meta
        st.success(
            f"Index loaded\n\n"
            f"- {meta.get('n_chunks', '?')} chunks\n"
            f"- {meta.get('dim', '?')}-dim embeddings\n"
            f"- {meta.get('bit_width', '?')}-bit compression\n"
            f"- model: `{meta.get('embed_model', '?')}`"
        )
    else:
        st.info("No index loaded yet — build or load one in the **Build Index** tab.")

    if st.session_state.messages and st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()


tab_chat, tab_build, tab_eval = st.tabs(["💬 Chat", "📚 Build Index", "📊 Evaluate"])


# ---------- Build Index tab ----------
with tab_build:
    st.subheader("Build a new index")
    uploaded_files = st.file_uploader("Upload .txt / .md files", type=["txt", "md"], accept_multiple_files=True)
    docs_dir = st.text_input("...or use an existing folder on disk", value="data")
    col_a, col_b = st.columns(2)
    with col_a:
        chunk_size = st.number_input("Chunk size (words)", value=220, min_value=20, step=10)
    with col_b:
        overlap = st.number_input("Chunk overlap (words)", value=40, min_value=0, step=5)

    col1, col2 = st.columns(2)
    with col1:
        build_clicked = st.button("🔨 Build index", type="primary", use_container_width=True)
    with col2:
        index_exists = INDEX_PATH.exists() and META_PATH.exists()
        load_clicked = st.button("📂 Load saved index", use_container_width=True, disabled=not index_exists)
        if not index_exists:
            st.caption("No saved index found in storage/ yet.")

    if build_clicked:
        with st.spinner("Chunking and embedding documents..."):
            source_dir = docs_dir
            if uploaded_files:
                tmp_dir = tempfile.mkdtemp()
                for f in uploaded_files:
                    (Path(tmp_dir) / f.name).write_bytes(f.read())
                source_dir = tmp_dir

            try:
                chunks = load_and_chunk_directory(source_dir, chunk_size=chunk_size, overlap=overlap)
            except Exception as e:
                st.error(f"Could not read documents: {e}")
                chunks = []

        if not chunks:
            st.error("No .txt/.md content found. Upload files or check the folder path.")
        else:
            with st.spinner(f"Embedding {len(chunks)} chunks..."):
                embedder = get_embedder(embed_model)
                texts = [c.text for c in chunks]
                vectors = embedder.embed(texts, is_query=False)

            with st.spinner("Building TurboVec index..."):
                store = TurboVecStore(dim=embedder.dim, bit_width=bit_width)
                ids = np.arange(1, len(chunks) + 1, dtype=np.uint64)
                store.add(vectors, ids)

                meta_store = MetadataStore()
                for doc_id, chunk in zip(ids, chunks):
                    meta_store.add(int(doc_id), chunk.text, chunk.source, chunk.chunk_index)

                STORAGE_DIR.mkdir(exist_ok=True)
                store.save(INDEX_PATH)
                meta_store.save(META_PATH)
                CONFIG_PATH.write_text(json.dumps({
                    "dim": embedder.dim, "bit_width": bit_width, "embed_model": embed_model,
                }))

            st.session_state.retriever = Retriever(embedder, store, meta_store)
            st.session_state.pipeline_loaded = True
            st.session_state.index_meta = {
                "n_chunks": len(chunks), "dim": embedder.dim, "bit_width": bit_width, "embed_model": embed_model,
            }
            st.success(f"Indexed {len(chunks)} chunks ({embedder.dim}-dim, {bit_width}-bit). Saved to {STORAGE_DIR}/")

    if load_clicked:
        # Prefer the config written at build time so dim/bit_width/model can never mismatch.
        if CONFIG_PATH.exists():
            cfg = json.loads(CONFIG_PATH.read_text())
            load_dim, load_bits, load_embed_model = cfg["dim"], cfg["bit_width"], cfg["embed_model"]
        else:
            load_bits, load_embed_model = bit_width, embed_model
            load_dim = None  # determined from the embedder below

        with st.spinner("Loading saved index..."):
            embedder = get_embedder(load_embed_model)
            load_dim = load_dim or embedder.dim
            store = TurboVecStore.load(INDEX_PATH, dim=load_dim, bit_width=load_bits)
            meta_store = MetadataStore.load(META_PATH)

        st.session_state.retriever = Retriever(embedder, store, meta_store)
        st.session_state.pipeline_loaded = True
        st.session_state.index_meta = {
            "n_chunks": len(meta_store._data), "dim": load_dim, "bit_width": load_bits, "embed_model": load_embed_model,
        }
        st.success(f"Loaded index from {STORAGE_DIR}/ ({len(meta_store._data)} chunks)")


# ---------- Chat tab ----------
with tab_chat:
    if not st.session_state.pipeline_loaded:
        st.warning("Build or load an index first — see the **Build Index** tab.")
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_sources(msg["sources"])

        question = st.chat_input("Ask a question about your documents...")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving and generating..."):
                    chunks = st.session_state.retriever.retrieve(question, top_k=top_k)
                    generator = get_generator(llm_model, groq_api_key)
                    try:
                        answer = generator.generate(question, chunks)
                    except Exception as e:
                        answer = (
                            f"⚠️ Groq request failed ({e}). Check that your API key is set "
                            f"(sidebar field or GROQ_API_KEY env var) — get one free at "
                            f"https://console.groq.com/keys"
                        )
                st.markdown(answer)
                if chunks:
                    render_sources(chunks)

            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": chunks})


# ---------- Evaluate tab ----------
with tab_eval:
    st.subheader("Recall@k vs. exact search")
    st.caption(
        "Measures how much retrieval quality each bit-width costs you, on your own corpus, "
        "against brute-force exact search as ground truth. See rag/eval.py for the methodology."
    )

    eval_docs_dir = st.text_input("Documents folder to evaluate", value=docs_dir, key="eval_docs_dir")
    eval_bits = st.multiselect("Bit widths to compare", [2, 4], default=[2, 4])
    eval_k = st.multiselect("k values", [1, 5, 10, 20], default=[1, 5, 10])
    num_queries = st.slider("Number of self-retrieval queries", 10, 200, 50)
    st.caption(
        "Uses real chunks from your corpus as queries (no labeled questions needed) — "
        "see rag/eval.py:select_self_retrieval_queries for why this is still a meaningful test."
    )

    if st.button("▶️ Run evaluation", type="primary"):
        if not eval_bits or not eval_k:
            st.error("Pick at least one bit width and one k value.")
        else:
            with st.spinner("Chunking and embedding documents for evaluation..."):
                eval_chunks = load_and_chunk_directory(eval_docs_dir, chunk_size=chunk_size, overlap=overlap)

            if not eval_chunks:
                st.error(f"No .txt/.md content found in {eval_docs_dir}")
            else:
                embedder = get_embedder(embed_model)
                texts = [c.text for c in eval_chunks]
                with st.spinner(f"Embedding {len(eval_chunks)} chunks..."):
                    corpus_vectors = embedder.embed(texts, is_query=False)
                query_vectors = select_self_retrieval_queries(corpus_vectors, num_queries)

                rows = []
                with st.spinner("Building indexes and computing recall@k..."), tempfile.TemporaryDirectory() as tmp:
                    for bits in eval_bits:
                        results = evaluate_bit_width(
                            corpus_vectors, query_vectors, bits, eval_k, f"{tmp}/eval_{bits}.tvim"
                        )
                        for r in results:
                            rows.append({
                                "bit_width": r.bit_width,
                                "k": r.k,
                                "recall@k": round(r.recall, 3),
                                "compression": f"{r.compression_ratio:.1f}x",
                                "index size (KB)": round(r.index_bytes / 1024, 1),
                                "build (ms)": round(r.build_seconds * 1000, 1),
                                "search (ms/query)": round(r.search_ms_per_query, 3),
                            })

                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)

                chart_df = df.pivot(index="k", columns="bit_width", values="recall@k")
                st.bar_chart(chart_df)

                raw_mb = corpus_vectors.nbytes / (1024 * 1024)
                st.caption(f"Raw float32 baseline: {raw_mb:.2f}MB for {len(eval_chunks)} chunks at {embedder.dim}-dim.")