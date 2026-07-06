"""ColBERT late-interaction reranker — PyLate or RAGatouille."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag_eval.core.schema import RetrievedChunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class ColBERTReranker:
    """Strategy pattern: PyLate or RAGatouille — same interface.

    Args:
        library: "pylate" (recommended) | "ragatouille"
        model: ColBERT model name or path
        device: "cuda" | "cpu"
        top_k: Number of chunks to return after reranking
    """

    def __init__(
        self,
        library: str = "pylate",
        model: str = "colbert-ir/colbertv2.0",
        device: str = "cuda",
        top_k: int = 10,
    ) -> None:
        self.library = library
        self.model_name = model
        self.device = device
        self.top_k = top_k
        self._reranker = None
        self._init()

    def _init(self) -> None:
        if self.library == "pylate":
            self._reranker = PyLateColBERT(
                model=self.model_name, device=self.device
            )
        elif self.library == "ragatouille":
            self._reranker = RAGatouillColBERT(model=self.model_name)
        else:
            raise ValueError(f"Unknown ColBERT library: {self.library!r}")

    def rerank(
        self, query: str, candidates: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        """Reranks candidates by ColBERT MaxSim score.

        Args:
            query: The original search query
            candidates: The previously retrieved chunk list (pool)

        Returns:
            The top_k chunks in descending ColBERT-score order.
        """
        if not candidates:
            return candidates
        return self._reranker.rerank(query, candidates)[: self.top_k]


# ---------------------------------------------------------------------------
# PyLate implementation
# ---------------------------------------------------------------------------

class PyLateColBERT:
    """ColBERT late-interaction via the pylate library."""

    def __init__(self, model: str, device: str = "cuda") -> None:
        try:
            from pylate import models, rank
            import torch

            if device == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA not found, ColBERT will run on CPU.")
                device = "cpu"

            logger.info(f"Loading PyLate ColBERT: {model} ({device})")
            self._model = models.ColBERT(model_name_or_path=model)
            self._rank = rank
            logger.info("PyLate ColBERT loaded.")
        except ImportError:
            raise ImportError("pylate not installed: pip install pylate")

    def rerank(
        self, query: str, candidates: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        documents = [c.chunk.text for c in candidates]

        # Document embeddings
        doc_embeddings = self._model.encode(
            documents,
            is_query=False,
            batch_size=8,
            show_progress_bar=False,
        )
        # Query embedding
        query_embedding = self._model.encode(
            [query],
            is_query=True,
            show_progress_bar=False,
        )

        # MaxSim scores — all document IDs in a single query list
        scores = self._rank.rerank(
            documents_ids=[list(range(len(documents)))],
            queries_embeddings=query_embedding,
            documents_embeddings=[doc_embeddings],
        )

        # Assign the score to the chunk
        ranked: List[RetrievedChunk] = []
        for score_item in scores[0]:
            idx = score_item["id"]
            score = float(score_item["score"])
            item = candidates[idx]
            item.retrieval_scores["colbert"] = score
            item.score = score
            ranked.append(item)

        return ranked


# ---------------------------------------------------------------------------
# RAGatouille implementation
# ---------------------------------------------------------------------------

class RAGatouillColBERT:
    """ColBERT via the ragatouille library — simpler API."""

    def __init__(self, model: str = "colbert-ir/colbertv2.0") -> None:
        try:
            from ragatouille import RAGPretrainedModel
            logger.info(f"Loading RAGatouille ColBERT: {model}")
            self._model = RAGPretrainedModel.from_pretrained(model)
            logger.info("RAGatouille ColBERT loaded.")
        except ImportError:
            raise ImportError("ragatouille not installed: pip install ragatouille")

    def rerank(
        self, query: str, candidates: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        documents = [c.chunk.text for c in candidates]
        doc_map = {c.chunk.text[:50]: c for c in candidates}

        results = self._model.rerank(query=query, documents=documents)

        ranked: List[RetrievedChunk] = []
        for item in results:
            text_key = item["content"][:50]
            if text_key in doc_map:
                chunk = doc_map[text_key]
                score = float(item.get("score", 0.0))
                chunk.retrieval_scores["colbert"] = score
                chunk.score = score
                ranked.append(chunk)

        return ranked
