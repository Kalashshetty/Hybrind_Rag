from __future__ import annotations

import os
from typing import List, Dict

import openai

from ai_codebase_assistant.retrieval.retriever import Retriever


class RAG:
    """RAG pipeline: retrieve relevant code and ask OpenAI to explain.

    Expects `OPENAI_API_KEY` to be set in environment.
    """

    def __init__(self, retriever: Retriever, openai_model: str = "gpt-5-mini") -> None:
        self.retriever = retriever
        self.model = openai_model
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set in environment")
        openai.api_key = key

    def answer(self, question: str, top_k: int = 5) -> Dict[str, object]:
        hits = self.retriever.hybrid_search(question, top_k=top_k)
        context = "\n\n".join([f"File: {h['metadata']['file_path']}\nName: {h['metadata']['name']}\n---\n{h['text']}" for h in hits])

        prompt = (
            "You are an AI assistant that explains code.\n"
            "Given the following code snippets and a question, provide a concise explanation and point to relevant files.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )

        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=800,
        )
        ans = resp["choices"][0]["message"]["content"]
        return {"answer": ans, "hits": hits}
