"""
Generator
---------
Uses Groq's free hosted API instead of a local LLM -- no multi-GB model
download, no local GPU/RAM requirement, works fine on a modest Windows
machine. Get a free key at https://console.groq.com/keys and set it as
the GROQ_API_KEY environment variable (or pass api_key= directly, or
drop it in a .env file -- this module loads .env automatically).

Default model is qwen/qwen3.6-27b -- one of Groq's two current recommended
production models (the other being openai/gpt-oss-120b, which is excluded
here since it's OpenAI-authored, even though it's open-weight and doesn't
touch OpenAI's API). The previous default, llama-3.3-70b-versatile, was
announced deprecated on 2026-06-17 with shutdown 2026-08-16, see
https://console.groq.com/docs/deprecations.
"""

from __future__ import annotations
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # picks up GROQ_API_KEY from a local .env file if present

DEFAULT_MODEL = "qwen/qwen3.6-27b"

SYSTEM_PROMPT = (
    "You are a precise assistant that answers ONLY using the provided context. "
    "If the context does not contain the answer, say you don't know -- do not "
    "use outside knowledge. Cite sources using the [n] markers from the context."
)


class Generator:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None):
        self.model = model
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))

    def generate(self, question: str, context_chunks: list[dict]) -> str:
        context_block = "\n\n".join(
            f"[{i+1}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(context_chunks)
        )
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above, with [n] citations."
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content