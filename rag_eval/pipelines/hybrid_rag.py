"""Pipeline 2: Hybrid RAG — BM25 + dense -> RRF fusion, recursive chunking."""
from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

from rag_eval.core.chunker import ChunkerFactory
from rag_eval.core.embedder import BaseEmbedder, EmbedderFactory
from rag_eval.core.llm_client import LLMClient, build_llm_client
from rag_eval.core.schema import Chunk, RAGResult
from rag_eval.core.sparse_store import BM25Store, BGESparseStore
from rag_eval.core.vector_store import ChromaStore
from rag_eval.pipelines.base import BasePipeline
from rag_eval.retrieval.hybrid import HybridRetriever
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class HybridRAGPipeline(BasePipeline):
    """BM25 + dense hybrid retrieval pipeline.

    - Chunking: recursive (512 chars, 64 overlap)
    - Retrieval: BM25 + BGE-M3 dense -> RRF fusion
    - Reranking: none
    """

    pipeline_name = "hybrid_rag"
    chunking_strategy = "recursive"

    def __init__(self, config: Dict[str, Any], base_dir: str | Path = ".") -> None:
        self.config = config
        self.base_dir = Path(base_dir)
        ret_cfg = config.get("retrieval", {})
        sparse_cfg = config.get("sparse", {})

        self.embedder: BaseEmbedder = EmbedderFactory.create(config["embedding"])
        self.llm: LLMClient = build_llm_client(config["llm"])

        chunk_cfg = self._get_chunk_config("recursive")
        self.chunker = ChunkerFactory.create("recursive", chunk_cfg)

        index_dir = self.base_dir / "chroma_db" / "hybrid_recursive"
        self.store = ChromaStore(
            persist_dir=index_dir,
            collection_name="akbank_hybrid_recursive",
        )

        self.bm25_path = index_dir / "bm25.pkl"
        self.bge_sparse_path = index_dir / "bge_sparse.jsonl.gz"

        self._bm25_store: BM25Store | None = None
        self._bge_sparse_store: BGESparseStore | None = None
        self._chunks: List[Chunk] = []

        self._retriever: HybridRetriever | None = None
        self._ret_cfg = ret_cfg
        self._sparse_cfg = sparse_cfg

    def _get_chunk_config(self, strategy: str) -> Dict[str, Any]:
        for s in self.config.get("chunking", {}).get("strategies", []):
            if s.get("name") == strategy:
                return s
        return {"chunk_size": 512, "chunk_overlap": 64}

    def is_indexed(self) -> bool:
        return not self.store.is_empty() and self.bm25_path.exists()

    def _build_retriever(self) -> HybridRetriever:
        return HybridRetriever(
            chroma_store=self.store,
            embedder=self.embedder,
            bm25_store=self._bm25_store,
            bge_sparse_store=self._bge_sparse_store,
            fusion=self._ret_cfg.get("fusion", "rrf"),
            top_k=self._ret_cfg.get("top_k", 10),
            pool_size=self._ret_cfg.get("pool_size", 50),
            rrf_k=self._ret_cfg.get("rrf_k", 60),
            alpha=self._ret_cfg.get("alpha", 0.6),
        )

    def ingest(self, pages: List[Dict[str, Any]], force: bool = False) -> None:
        if self.is_indexed():
            if not force:
                logger.info(f"[{self.pipeline_name}] Index already exists, loading.")
                self._load_sparse_stores()
                self._retriever = self._build_retriever()
                return
            logger.info(f"[{self.pipeline_name}] --force: deleting existing index.")
            self.store.delete_collection()
            for path in [self.bm25_path, self.bge_sparse_path]:
                if path.exists():
                    path.unlink()

        logger.info(f"[{self.pipeline_name}] Chunking starting...")
        chunks = self.chunker.chunk(pages)
        self._chunks = chunks
        logger.info(f"[{self.pipeline_name}] processing {len(chunks)} chunks...")

        batch_size = self.config.get("embedding", {}).get("batch_size", 32)
        all_sparse_weights = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            dense_embs = self.embedder.embed_documents(texts)

            # BGE-M3 sparse weights (if available)
            try:
                sparse_weights = self.embedder.encode_sparse(texts)
            except (AttributeError, NotImplementedError):
                sparse_weights = [{} for _ in texts]

            for chunk, emb, sw in zip(batch, dense_embs, sparse_weights):
                chunk.embedding = emb.tolist()
                chunk.sparse_weights = sw
            all_sparse_weights.extend(sparse_weights)

        # Add to ChromaDB
        self.store.upsert_chunks(chunks)

        # BM25 index
        bm25 = BM25Store(
            k1=self._sparse_cfg.get("k1", 1.5),
            b=self._sparse_cfg.get("b", 0.75),
        )
        bm25.build(chunks)
        bm25.save(self.bm25_path)
        self._bm25_store = bm25

        # BGE sparse index
        bge_sparse = BGESparseStore()
        bge_sparse.build(chunks, all_sparse_weights)
        bge_sparse.save(self.bge_sparse_path)
        self._bge_sparse_store = bge_sparse

        self._retriever = self._build_retriever()
        logger.info(f"[{self.pipeline_name}] Indexing complete: {len(chunks)} chunks.")

    def _load_sparse_stores(self) -> None:
        if self.bm25_path.exists():
            self._bm25_store = BM25Store.load(self.bm25_path)
        if self.bge_sparse_path.exists() and self._chunks:
            self._bge_sparse_store = BGESparseStore.load(
                self.bge_sparse_path, self._chunks
            )

    def query(self, question: str) -> RAGResult:
        if self._retriever is None:
            raise RuntimeError("query() cannot be used before ingest() is called.")

        t0 = time.time()
        retrieved = self._retriever.search(question)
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
