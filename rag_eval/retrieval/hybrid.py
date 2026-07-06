"""Hybrid retrieval: dense + BM25/sparse -> RRF or weighted fusion."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from rag_eval.core.schema import RetrievedChunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# RRF Fusion
# ---------------------------------------------------------------------------

class RRFFusion:
    """Reciprocal Rank Fusion (Cormack et al., 2009).

    Produces a single merged ranking from multiple ranked lists.
    Requires no score normalization; rank position is enough.

    score(d) = Σ_i 1 / (k + rank_i(d))
    """

    def __init__(self, k: int = 60) -> None:
        self.k = k

    def fuse(self, *ranked_lists: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Merges multiple ranked lists.

        Args:
            *ranked_lists: Ranked lists, each a list of RetrievedChunks.

        Returns:
            A merged list sorted by RRF score.
        """
        rrf_scores: Dict[str, float] = defaultdict(float)
        chunk_registry: Dict[str, RetrievedChunk] = {}

        for ranked in ranked_lists:
            for rank, item in enumerate(ranked, start=1):
                cid = item.chunk.chunk_id
                rrf_scores[cid] += 1.0 / (self.k + rank)
                if cid not in chunk_registry:
                    chunk_registry[cid] = item

        merged: List[RetrievedChunk] = []
        for cid, rrf_score in sorted(rrf_scores.items(), key=lambda x: -x[1]):
            item = chunk_registry[cid]
            item.retrieval_scores["rrf"] = rrf_score
            item.score = rrf_score
            merged.append(item)

        return merged


# ---------------------------------------------------------------------------
# Weighted fusion
# ---------------------------------------------------------------------------

class WeightedFusion:
    """alpha * dense_score + (1-alpha) * sparse_score fusion.

    Standardizes scores at different scales via min-max normalization.
    """

    def __init__(self, alpha: float = 0.6) -> None:
        self.alpha = alpha

    def fuse(
        self,
        dense: List[RetrievedChunk],
        sparse: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        dense_norm = self._normalize(dense, "dense")
        sparse_norm = self._normalize(sparse, "sparse")

        combined: Dict[str, RetrievedChunk] = {}
        for item in dense_norm:
            combined[item.chunk.chunk_id] = item

        for item in sparse_norm:
            cid = item.chunk.chunk_id
            if cid in combined:
                d_score = combined[cid].retrieval_scores.get("dense_norm", 0.0)
                s_score = item.retrieval_scores.get("sparse_norm", 0.0)
                weighted = self.alpha * d_score + (1 - self.alpha) * s_score
                combined[cid].score = weighted
                combined[cid].retrieval_scores["sparse_norm"] = s_score
                combined[cid].retrieval_scores["weighted"] = weighted
            else:
                item.score = (1 - self.alpha) * item.retrieval_scores.get("sparse_norm", 0.0)
                combined[cid] = item

        return sorted(combined.values(), key=lambda x: -x.score)

    @staticmethod
    def _normalize(
        items: List[RetrievedChunk], label: str
    ) -> List[RetrievedChunk]:
        if not items:
            return items
        scores = [i.score for i in items]
        min_s, max_s = min(scores), max(scores)
        rng = max_s - min_s if max_s > min_s else 1.0
        for item in items:
            norm = (item.score - min_s) / rng
            item.retrieval_scores[f"{label}_norm"] = norm
        return items


# ---------------------------------------------------------------------------
# Hybrid Retriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Hybrid search engine using dense + BM25/sparse fusion.

    Usage::

        retriever = HybridRetriever(
            chroma_store=store,
            bm25_store=bm25,
            embedder=embedder,
            fusion="rrf",
            top_k=10,
            pool_size=50,
        )
        results = retriever.search("Akbank net profit 2024")
    """

    def __init__(
        self,
        chroma_store,           # ChromaStore
        embedder,               # BaseEmbedder
        bm25_store=None,        # BM25Store (optional)
        bge_sparse_store=None,  # BGESparseStore (optional)
        fusion: str = "rrf",    # "rrf" | "weighted"
        top_k: int = 10,
        pool_size: int = 50,
        rrf_k: int = 60,
        alpha: float = 0.6,
    ) -> None:
        self.chroma_store = chroma_store
        self.embedder = embedder
        self.bm25_store = bm25_store
        self.bge_sparse_store = bge_sparse_store
        self.top_k = top_k
        self.pool_size = pool_size

        if fusion == "rrf":
            self._fusion = RRFFusion(k=rrf_k)
        elif fusion == "weighted":
            self._fusion = WeightedFusion(alpha=alpha)
        else:
            raise ValueError(f"Unknown fusion strategy: {fusion!r}")

        self.fusion_name = fusion

    def search(self, query: str) -> List[RetrievedChunk]:
        """Full hybrid search: dense + sparse fusion."""
        query_emb = self.embedder.embed_query(query)

        # 1. Dense retrieval
        dense_results = self.chroma_store.query(query_emb, top_k=self.pool_size)

        ranked_lists = [dense_results]

        # 2. BM25 sparse retrieval
        if self.bm25_store is not None:
            bm25_results = self.bm25_store.search(query, top_k=self.pool_size)
            ranked_lists.append(bm25_results)

        # 3. BGE sparse retrieval
        if self.bge_sparse_store is not None:
            query_sparse = self.embedder.encode_sparse([query])[0]
            bge_sparse_results = self.bge_sparse_store.search(
                query_sparse, top_k=self.pool_size
            )
            ranked_lists.append(bge_sparse_results)

        # 4. Fusion
        if len(ranked_lists) == 1:
            fused = dense_results
        elif self.fusion_name == "rrf":
            fused = self._fusion.fuse(*ranked_lists)
        else:
            # Weighted fusion: first list is dense, the rest are sparse
            if len(ranked_lists) == 2:
                fused = self._fusion.fuse(dense_results, ranked_lists[1])
            else:
                # Multiple sparse sources: first RRF among themselves
                rrf = RRFFusion(k=60)
                merged_sparse = rrf.fuse(*ranked_lists[1:])
                fused = self._fusion.fuse(dense_results, merged_sparse)

        return fused[: self.top_k]
