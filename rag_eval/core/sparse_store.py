"""Sparse index: BM25 + BGE-M3 sparse vectors.

BM25Okapi  -> pure lexical matching (no GPU required)
BGE sparse -> token-weighted sparse vectors (BGEEmbedder.encode_sparse)

The two are produced as separate signals; they are merged in hybrid.py.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rag_eval.core.schema import Chunk, RetrievedChunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# BM25 store
# ---------------------------------------------------------------------------

class BM25Store:
    """Builds and queries a BM25 index using the rank_bm25 library."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._bm25 = None
        self._chunks: List[Chunk] = []

    def build(self, chunks: List[Chunk]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("rank_bm25 not installed: pip install rank-bm25")

        self._chunks = chunks
        tokenized = [self._tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized, k1=self.k1, b=self.b)
        logger.info(f"BM25 index built: {len(chunks)} documents")

    def search(self, query: str, top_k: int = 50) -> List[RetrievedChunk]:
        if self._bm25 is None:
            raise RuntimeError("Cannot search before BM25Store.build() is called.")

        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)

        # Normalization: [0, 1]
        max_score = max(scores) if max(scores) > 0 else 1.0
        norm_scores = scores / max_score

        indexed = sorted(enumerate(norm_scores), key=lambda x: -x[1])[:top_k]
        results: List[RetrievedChunk] = []
        for idx, score in indexed:
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=float(score),
                    retrieval_scores={"bm25": float(score)},
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        import pickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"bm25": self._bm25, "chunks": self._chunks}, f)
        logger.info(f"BM25 index saved: {path}")

    @classmethod
    def load(cls, path: str | Path, k1: float = 1.5, b: float = 0.75) -> "BM25Store":
        import pickle
        store = cls(k1=k1, b=b)
        with open(path, "rb") as f:
            data = pickle.load(f)
        store._bm25 = data["bm25"]
        store._chunks = data["chunks"]
        logger.info(f"BM25 index loaded: {path} ({len(store._chunks)} documents)")
        return store

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple whitespace-based tokenization + lowercasing."""
        return text.lower().split()


# ---------------------------------------------------------------------------
# BGE-M3 sparse store
# ---------------------------------------------------------------------------

class BGESparseStore:
    """Stores and queries the output of BGEEmbedder.encode_sparse().

    Storage format: gzip-compressed JSONL
        {"chunk_id": "...", "weights": {"token_id": weight, ...}}
    """

    def __init__(self) -> None:
        self._index: Dict[str, Dict[str, float]] = {}   # chunk_id -> {tok: wt}
        self._id_to_chunk: Dict[str, Chunk] = {}

    def build(self, chunks: List[Chunk], sparse_weights: List[Dict[str, float]]) -> None:
        for chunk, weights in zip(chunks, sparse_weights):
            self._index[chunk.chunk_id] = weights
            self._id_to_chunk[chunk.chunk_id] = chunk
        logger.info(f"BGE sparse index built: {len(chunks)} documents")

    def search(
        self,
        query_weights: Dict[str, float],
        top_k: int = 50,
    ) -> List[RetrievedChunk]:
        scores: Dict[str, float] = {}
        for chunk_id, doc_weights in self._index.items():
            score = sum(
                query_weights.get(tok, 0.0) * wt
                for tok, wt in doc_weights.items()
            )
            if score > 0:
                scores[chunk_id] = score

        if not scores:
            return []

        max_score = max(scores.values())
        results: List[RetrievedChunk] = []
        for chunk_id, score in sorted(scores.items(), key=lambda x: -x[1])[:top_k]:
            norm_score = score / max_score
            results.append(
                RetrievedChunk(
                    chunk=self._id_to_chunk[chunk_id],
                    score=norm_score,
                    retrieval_scores={"bge_sparse": norm_score},
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(str(path), "wt", encoding="utf-8") as f:
            for chunk_id, weights in self._index.items():
                chunk = self._id_to_chunk[chunk_id]
                row = {
                    "chunk_id": chunk_id,
                    "weights": weights,
                    "page_num": chunk.page_num,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info(f"BGE sparse index saved: {path}")

    @classmethod
    def load(cls, path: str | Path, chunks: List[Chunk]) -> "BGESparseStore":
        store = cls()
        chunk_map = {c.chunk_id: c for c in chunks}

        with gzip.open(str(path), "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                chunk_id = row["chunk_id"]
                store._index[chunk_id] = row["weights"]
                if chunk_id in chunk_map:
                    store._id_to_chunk[chunk_id] = chunk_map[chunk_id]

        logger.info(f"BGE sparse index loaded: {path} ({len(store._index)} documents)")
        return store
