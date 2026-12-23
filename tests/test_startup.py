"""Regression tests for the two startup blockers.

1. `import app.main` used to fail with a circular import through
   `app/core/__init__.py`, but the test suite masked it by importing
   `Container` first. A fresh subprocess cannot hide behind import order.
2. `build_real_container()` passed `store=GenerationService()` instead of
   `ChromaStore(client)`, so the real app crashed on startup while tests
   that inject a hand-built container passed.
"""
import os
import subprocess
import sys

import chromadb

import app.core.container as container_module
from app.storage.vector_store import ChromaStore


def test_main_imports_in_a_fresh_process():
    env = {**os.environ, "GROQ_API_KEY": os.environ.get("GROQ_API_KEY", "test-key")}
    result = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_build_real_container_uses_a_chroma_store(monkeypatch):
    class FakeService:
        pass

    monkeypatch.setattr(container_module, "EmbeddingService", FakeService)
    monkeypatch.setattr(container_module, "RerankerService", FakeService)
    monkeypatch.setattr(container_module, "GenerationService", FakeService)
    monkeypatch.setattr(
        container_module.chromadb,
        "PersistentClient",
        lambda path: chromadb.EphemeralClient(),
    )

    container = container_module.build_real_container()

    assert isinstance(container.store, ChromaStore)
    assert container.pipeline is None  # empty store, no documents yet
