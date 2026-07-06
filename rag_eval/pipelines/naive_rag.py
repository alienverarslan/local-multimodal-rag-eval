"""Pipeline 1: Naive RAG — pure dense retrieval, fixed-size chunking."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from rag_eval.core.chunker import ChunkerFactory
from rag_eval.core.embedder import BaseEmbedder, EmbedderFactory
from rag_eval.core.llm_client import LLMClient, build_llm_client
from rag_eval.core.schema import RAGResult
from rag_eval.core.vector_store import ChromaStore
from rag_eval.pipelines.base import BasePipeline
from rag_eval.retrieval.dense import DenseRetriever
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class NaiveRAGPipeline(BasePipeline):
    """Simple dense retrieval + LLM generation pipeline.

    - Chunking: fixed-size (512 chars, 64 overlap)
    - Retrieval: cosine similarity (ChromaDB)
    - Reranking: none
    - Hybrid: none
    """

    pipeline_name = "naive_rag"
    chunking_strategy = "fixed"

    def __init__(self, config: Dict[str, Any], base_dir: str | Path = ".") -> None:
        self.config = config
        self.base_dir = Path(base_dir)

        self.embedder: BaseEmbedder = EmbedderFactory.create(config["embedding"])
        self.llm: LLMClient = build_llm_client(config["llm"])

        chunk_cfg = self._get_chunk_config("fixed")
        self.chunker = ChunkerFactory.create("fixed", chunk_cfg)

        self.store = ChromaStore(
            persist_dir=self.base_dir / "chroma_db" / "naive_fixed",
            collection_name="akbank_naive_fixed",
        )

        self.retriever = DenseRetriever(
            chroma_store=self.store,
            embedder=self.embedder,
            top_k=config.get("retrieval", {}).get("top_k", 10),
        )

    def _get_chunk_config(self, strategy: str) -> Dict[str, Any]:
        for s in self.config.get("chunking", {}).get("strategies", []):
            if s.get("name") == strategy:
                return s
        return {"chunk_size": 512, "chunk_overlap": 64}

    def is_indexed(self) -> bool:
        return not self.store.is_empty()

    def ingest(self, pages: List[Dict[str, Any]], force: bool = False) -> None:
        if self.is_indexed():
            if not force:
                logger.info(f"[{self.pipeline_name}] Index already exists, skipping.")
                return
            logger.info(f"[{self.pipeline_name}] --force: deleting existing index.")
            self.store.delete_collection()

        logger.info(f"[{self.pipeline_name}] Chunking starting...")
        chunks = self.chunker.chunk(pages)
        logger.info(f"[{self.pipeline_name}] sending {len(chunks)} chunks to embedding...")

        # Batch embedding
        batch_size = self.config.get("embedding", {}).get("batch_size", 32)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.embedder.embed_documents(texts)
            for chunk, emb in zip(batch, embeddings):
                chunk.embedding = emb.tolist()

        self.store.upsert_chunks(chunks)
        logger.info(f"[{self.pipeline_name}] Indexing complete: {len(chunks)} chunks.")

    def query(self, question: str) -> RAGResult:
        t0 = time.time()
        retrieved = self.retriever.search(question)
        context = self._build_context(retrieved)
        prompt = self._format_prompt(context, question)
        answer = self.llm.complete([{"role": "user", "content": prompt}])
        latency_ms = (time.time() - t0) * 1000

        return RAGResult(
            question=question,
            answer=answer,
            retrieved_chunks=retrieved,
            pipeline_name=self.pipeline_name,
            chunking_strategy=self.chunking_strategy,
            latency_ms=latency_ms,
        )
