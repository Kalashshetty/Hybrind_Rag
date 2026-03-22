from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from ai_codebase_assistant.parsing.parser import CodeChunk


class Indexer:
    """Build and persist FAISS + BM25 indexes for a repo.

    - Embeddings produced with `all-MiniLM-L6-v2`.
    - FAISS uses inner-product on L2-normalized vectors for cosine similarity.
    - BM25 built with tokenized raw text.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self, repo_dir: str) -> None:
        self.repo_dir = repo_dir
        self.index_dir = os.path.join(repo_dir, "_index")
        os.makedirs(self.index_dir, exist_ok=True)
        self.model = SentenceTransformer(self.MODEL_NAME)
        self.faiss_index: faiss.Index = None  # type: ignore
        self.metadata: List[Dict[str, Any]] = []
        self.texts: List[str] = []
        self.bm25: BM25Okapi | None = None

    def build(self, chunks: List[CodeChunk]) -> None:
        # prepare texts and metadata
        self.texts = [c.text for c in chunks]
        self.metadata = [
            {"file_path": c.file_path, "name": c.name, "lang": c.lang}
            for c in chunks
        ]

        # BM25
        tokenized = [t.split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)

        # embeddings
        emb = self.model.encode(self.texts, show_progress_bar=True, convert_to_numpy=True)
        # normalize for cosine
        faiss.normalize_L2(emb)
        dim = emb.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(emb.astype('float32'))

        # persist
        faiss.write_index(self.faiss_index, os.path.join(self.index_dir, "index.faiss"))
        with open(os.path.join(self.index_dir, "meta.pkl"), "wb") as fh:
            pickle.dump({"metadata": self.metadata, "texts": self.texts}, fh)
        with open(os.path.join(self.index_dir, "bm25.pkl"), "wb") as fh:
            pickle.dump(self.bm25, fh)

    def load(self) -> None:
        idx_path = os.path.join(self.index_dir, "index.faiss")
        meta_path = os.path.join(self.index_dir, "meta.pkl")
        bm25_path = os.path.join(self.index_dir, "bm25.pkl")
        if os.path.exists(idx_path):
            self.faiss_index = faiss.read_index(idx_path)
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as fh:
                data = pickle.load(fh)
                self.metadata = data.get("metadata", [])
                self.texts = data.get("texts", [])
        if os.path.exists(bm25_path):
            with open(bm25_path, "rb") as fh:
                self.bm25 = pickle.load(fh)

    def search_faiss(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(emb)
        D, I = self.faiss_index.search(emb.astype('float32'), top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx < 0:
                continue
            results.append((int(idx), float(score)))
        return results

    def search_bm25(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        if self.bm25 is None:
            return []
        q_tokens = query.split()
        scores = self.bm25.get_scores(q_tokens)
        idxs = list(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k])
        return [(i, float(scores[i])) for i in idxs]
