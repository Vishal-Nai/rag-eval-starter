import os

import ollama
import pytest

from config import DB_DIR, LLM_MODEL
from rag import RAG


def pytest_collection_modifyitems(config, items):
    """Skip tests that need the vector store or Ollama when they aren't available."""
    if not os.path.isdir(DB_DIR):
        reason = "no vector store; run `python ingest.py` first"
    else:
        try:
            installed = {m.model for m in ollama.list().models}
            reason = None if LLM_MODEL in installed else f"`ollama pull {LLM_MODEL}` first"
        except Exception:
            reason = "Ollama is not running"
    if reason:
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def rag():
    return RAG()
