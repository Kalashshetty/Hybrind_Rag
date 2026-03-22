from __future__ import annotations

import os
from typing import Dict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from ai_codebase_assistant.ingestion.ingest import RepoIngestor
from ai_codebase_assistant.parsing.parser import CodeParser
from ai_codebase_assistant.indexing.indexer import Indexer
from ai_codebase_assistant.retrieval.retriever import Retriever
from ai_codebase_assistant.rag.rag import RAG

app = FastAPI()

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# load .env from project root (if present)
load_dotenv(os.path.join(BASE_DIR, ".env"))
REPOS_DIR = os.path.join(BASE_DIR, "repos")
os.makedirs(REPOS_DIR, exist_ok=True)


@app.post("/load_repo")
async def load_repo(payload: Dict[str, str]):
    url = payload.get("repo_url")
    if not url:
        raise HTTPException(status_code=400, detail="repo_url required")
    ingest = RepoIngestor(REPOS_DIR)
    local = ingest.clone_repo(url)

    parser = CodeParser(local)
    chunks = parser.parse()

    indexer = Indexer(local)
    indexer.build(chunks)

    return {"status": "indexed", "repo_name": os.path.basename(local)}


@app.post("/ask_question")
async def ask_question(payload: Dict[str, str]):
    repo_name = payload.get("repo_name")
    question = payload.get("question")
    if not repo_name or not question:
        raise HTTPException(status_code=400, detail="repo_name and question required")
    repo_dir = os.path.join(REPOS_DIR, repo_name)
    if not os.path.exists(repo_dir):
        raise HTTPException(status_code=404, detail="repo not found")

    indexer = Indexer(repo_dir)
    indexer.load()
    retriever = Retriever(indexer)
    rag = RAG(retriever)
    resp = rag.answer(question)
    return resp
