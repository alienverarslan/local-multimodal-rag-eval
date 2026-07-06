"""Abstract base class that all RAG pipelines must implement."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from rag_eval.core.schema import RAGResult


RAG_PROMPT = """Answer the question using only the context provided below.
The context is from the Akbank 4Q2025 Earnings Presentation.
If the context does not contain enough information to answer, say so explicitly — do not guess.
Keep your answer concise and in English.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


class BasePipeline(ABC):
    """Base class for all RAG pipelines."""

    pipeline_name: str = "base"
    chunking_strategy: str = "none"

    @abstractmethod
    def ingest(self, pages: List[Dict[str, Any]]) -> None:
        """Builds an index from PDF pages. Must be idempotent."""

    @abstractmethod
    def query(self, question: str) -> RAGResult:
        """Runs a single question through the pipeline."""

    def batch_query(self, questions: List[str]) -> List[RAGResult]:
        """Runs a list of questions sequentially. Subclasses may override."""
        return [self.query(q) for q in questions]

    def is_indexed(self) -> bool:
        """Checks whether the index has already been built."""
        return False

    @property
    def prompt_template(self) -> str:
        return RAG_PROMPT

    def _build_context(self, chunks) -> str:
        """Builds the context text from a list of RetrievedChunks."""
        parts = []
        for i, rc in enumerate(chunks, start=1):
            parts.append(
                f"[Source {i} — Page {rc.chunk.page_num}]\n{rc.chunk.text}"
            )
        return "\n\n".join(parts)

    def _format_prompt(self, context: str, question: str) -> str:
        return self.prompt_template.format(context=context, question=question)
