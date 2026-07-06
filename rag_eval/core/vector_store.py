"""ChromaDB vector store — an isolated collection per pipeline."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from rag_eval.core.schema import Chunk, RetrievedChunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class ChromaStore:
    """A thin wrapper around ChromaDB's PersistentClient.

    Uses a separate collection for each pipeline x chunking strategy,
    so that different indexing approaches do not interfere with each other.
    """

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str,
        distance: str = "cosine",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.distance = distance
        self._collection = None
        self._client = None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            import chromadb
        except ImportError:
            raise ImportError("chromadb not installed: pip install chromadb")

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance},
        )
        return self._collection

    # ------------------------------------------------------------------

    def upsert_chunks(self, chunks: List[Chunk], batch_size: int = 128) -> None:
        """Adds chunks together with their already-computed embeddings."""
        col = self._get_collection()
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            ids = [c.chunk_id for c in batch]
            embeddings = [
                c.embedding if c.embedding is not None else [0.0] * 1024
                for c in batch
            ]
            documents = [c.text for c in batch]
            metadatas = [
                {
                    "page_num": c.page_num,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    **{k: str(v) for k, v in c.metadata.items()},
                }
                for c in batch
            ]
            col.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        logger.info(f"[{self.collection_name}] {len(chunks)} chunks upserted.")

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None,
        include_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Returns the top_k nearest chunks by cosine similarity."""
        col = self._get_collection()

        kwargs: Dict[str, Any] = dict(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        result = col.query(**kwargs)
        retrieved: List[RetrievedChunk] = []

        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite -> convert to similarity
            score = 1.0 - dist / 2.0 if self.distance == "cosine" else -dist

            chunk = Chunk(
                chunk_id=chunk_id,
                text=doc,
                page_num=int(meta.get("page_num", 0)),
                char_start=int(meta.get("char_start", 0)),
                char_end=int(meta.get("char_end", 0)),
                metadata=meta,
            )
            retrieved.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    retrieval_scores={"dense": score},
                )
            )

        return retrieved

    def get_by_ids(self, ids: List[str]) -> List[Chunk]:
        """Fetches the chunks with the given IDs."""
        col = self._get_collection()
        result = col.get(ids=ids, include=["documents", "metadatas"])
        chunks: List[Chunk] = []
        for chunk_id, doc, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=doc,
                    page_num=int(meta.get("page_num", 0)),
                    char_start=int(meta.get("char_start", 0)),
                    char_end=int(meta.get("char_end", 0)),
                    metadata=meta,
                )
            )
        return chunks

    def count(self) -> int:
        """Total number of documents in the collection."""
        try:
            col = self._get_collection()
            return col.count()
        except Exception:
            return 0

    def is_empty(self) -> bool:
        return self.count() == 0

    def delete_collection(self) -> None:
        col_name = self.collection_name
        client = self._get_collection()  # ensure client initialized
        self._client.delete_collection(col_name)
        self._collection = None
        logger.info(f"Collection deleted: {col_name}")
