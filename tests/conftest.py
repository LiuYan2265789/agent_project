import hashlib

import pytest
from langchain_core.embeddings import Embeddings

from rag.vector_store import VectorStore


class LocalEmbeddings(Embeddings):
    """只用于生命周期和范围测试，不用于评价语义检索质量。"""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [value / 255 for value in digest]


@pytest.fixture(autouse=True)
def disable_external_tracing(monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


@pytest.fixture
def store(tmp_path):
    return VectorStore(root=tmp_path, embeddings=LocalEmbeddings())
