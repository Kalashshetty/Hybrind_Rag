from __future__ import annotations

from typing import List, Dict, Any

from ai_codebase_assistant.indexing.indexer import Indexer


class Retriever:
    """Hybrid retriever that combines FAISS and BM25 results."""

    def __init__(self, indexer: Indexer) -> None:
        self.indexer = indexer

    def hybrid_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        faiss_res = self.indexer.search_faiss(query, top_k=top_k)
        bm25_res = self.indexer.search_bm25(query, top_k=top_k)

        # collect scored ids
        scores: Dict[int, float] = {}
        for idx, s in faiss_res:
            scores[idx] = scores.get(idx, 0.0) + s
        for idx, s in bm25_res:
            scores[idx] = scores.get(idx, 0.0) + s

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        out = []
        for idx, score in ranked:
            meta = self.indexer.metadata[idx]
            text = self.indexer.texts[idx]
            out.append({"score": score, "metadata": meta, "text": text, "index": idx})
        return out
