"""CLI entry: simple helper to run the API via uvicorn."""
import os
import uvicorn

if __name__ == "__main__":
    host = os.environ.get("ACA_HOST", "127.0.0.1")
    port = int(os.environ.get("ACA_PORT", "8000"))
    uvicorn.run("ai_codebase_assistant.api.main:app", host=host, port=port, reload=True)
