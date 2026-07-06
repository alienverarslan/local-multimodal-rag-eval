"""Shared data models — every pipeline uses these dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Chunk:
    """A single text chunk extracted from the PDF."""
    chunk_id: str
    text: str
    page_num: int
    char_start: int
    char_end: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    sparse_weights: Optional[Dict[str, float]] = None

    def __len__(self) -> int:
        return len(self.text)


@dataclass
class RetrievedChunk:
    """A chunk returned by a search query, plus its scoring info."""
    chunk: Chunk
    score: float
    retrieval_scores: Dict[str, float] = field(default_factory=dict)
    # Example: {"dense": 0.87, "bm25": 0.65, "rrf": 0.92, "colbert": 0.88}


@dataclass
class RAGResult:
    """The full result a pipeline produces for a single question."""
    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    pipeline_name: str
    chunking_strategy: str
    latency_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def contexts(self) -> List[str]:
        """RAGAS-compatible context list."""
        return [rc.chunk.text for rc in self.retrieved_chunks]

    @property
    def context_pages(self) -> List[int]:
        return [rc.chunk.page_num for rc in self.retrieved_chunks]


@dataclass
class QAPair:
    """Question-answer pair used for evaluation."""
    question: str
    ground_truth: str
    source_pages: List[int]
    question_type: str          # factoid | comparison | multi_hop
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Full RAGAS evaluation result for a pipeline."""
    pipeline_name: str
    chunking_strategy: str
    metrics: Dict[str, float]           # metric_name -> score
    per_question: List[Dict[str, Any]]  # per-question details
    n_questions: int
    mean_latency_ms: float
