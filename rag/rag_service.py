from rag.vector_store import VectorStore


class RagService:
    """向 Agent 提供原文证据，不再额外调用一次模型生成检索总结。"""

    def __init__(self, vector_store=None):
        self.vector_store = vector_store or VectorStore()

    def retrieve_docs(self, query, document_ids):
        return self.vector_store.search(query, document_ids)

    def read_document(self, document_id, document_ids):
        return self.vector_store.read_document(document_id, document_ids)
