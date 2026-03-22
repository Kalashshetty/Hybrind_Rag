# AI Codebase Assistant

Minimal production-ready codebase that ingests a GitHub repository, parses code, indexes with FAISS and BM25, and provides a RAG-based question answering API and Streamlit UI.

Run (example):

1. Create a venv and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Start the FastAPI server:

```bash
uvicorn ai_codebase_assistant.api.main:app --reload --host 127.0.0.1 --port 8000
```

3. Start the Streamlit UI:

```bash
streamlit run ai-codebase-assistant/ui/app.py
```
