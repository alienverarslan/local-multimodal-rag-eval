"""Pure dense retriever — ChromaDB cosine similarity only."""
from __future__ import annotations

from typing import List

from rag_eval.core.schema import RetrievedChunk


class DenseRetriever:
    """Searches using only dense embeddings; no sparse signal."""

    def __init__(self, chroma_store, embedder, top_k: int = 10) -> None:
        self.chroma_store = chroma_store
        self.embedder = embedder
        self.top_k = top_k

    def search(self, query: str) -> List[RetrievedChunk]:
        query_emb = self.embedder.embed_query(query)
        return self.chroma_store.query(query_emb, top_k=self.top_k)
