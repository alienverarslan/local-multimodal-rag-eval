"""Pipeline 3: Hybrid + ColBERT reranking — semantic chunking, RRF + ColBERT."""
from __future__ import annotations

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
from rag_eval.retrieval.colbert_reranker import ColBERTReranker
from rag_eval.retrieval.hybrid import HybridRetriever
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class HybridColBERTRAGPipeline(BasePipeline):
    """Hybrid retrieval + ColBERT late-interaction reranking pipeline.

    - Chunking: semantic breakpoint
    - Retrieval: BM25 + dense -> RRF (pool=30)
    - Reranking: ColBERT MaxSim (PyLate)
    - Final top_k: 10
    """

    pipeline_name = "hybrid_colbert_rag"
    chunking_strategy = "semantic"

    def __init__(self, config: Dict[str, Any], base_dir: str | Path = ".") -> None:
        self.config = config
        self.base_dir = Path(base_dir)
        self.ret_cfg = config.get("retrieval", {})
        self.colbert_cfg = config.get("colbert", {})
        self.sparse_cfg = config.get("sparse", {})

        self.embedder: BaseEmbedder = EmbedderFactory.create(config["embedding"])
        self.llm: LLMClient = build_llm_client(config["llm"])

        chunk_cfg = self._get_chunk_config("semantic")
        self.chunker = ChunkerFactory.create("semantic", chunk_cfg, embedder=self.embedder)

        index_dir = self.base_dir / "chroma_db" / "hybrid_colbert_semantic"
        self.store = ChromaStore(
            persist_dir=index_dir,
            collection_name="akbank_hybrid_colbert_semantic",
        )
        self.bm25_path = index_dir / "bm25.pkl"
        self.bge_sparse_path = index_dir / "bge_sparse.jsonl.gz"

        self._bm25_store: BM25Store | None = None
        self._bge_sparse_store: BGESparseStore | None = None
        self._chunks: List[Chunk] = []
        self._retriever: HybridRetriever | None = None

        self.reranker = ColBERTReranker(
            library=self.colbert_cfg.get("library", "pylate"),
            model=self.colbert_cfg.get("model", "colbert-ir/colbertv2.0"),
            device=config.get("embedding", {}).get("device", "cuda"),
            top_k=self.ret_cfg.get("top_k", 10),
        )

    def _get_chunk_config(self, strategy: str) -> Dict[str, Any]:
        for s in self.config.get("chunking", {}).get("strategies", []):
            if s.get("name") == strategy:
                return s
        return {"breakpoint_threshold": 0.8, "min_chunk_size": 100}

    def is_indexed(self) -> bool:
        return not self.store.is_empty() and self.bm25_path.exists()

    def ingest(self, pages: List[Dict[str, Any]], force: bool = False) -> None:
        if self.is_indexed():
            if not force:
                logger.info(f"[{self.pipeline_name}] Index exists, loading.")
                self._load_sparse_stores()
                self._build_retriever()
                return
            logger.info(f"[{self.pipeline_name}] --force: deleting existing index.")
            self.store.delete_collection()
            for path in [self.bm25_path, self.bge_sparse_path]:
                if path.exists():
                    path.unlink()

        logger.info(f"[{self.pipeline_name}] Semantic chunking starting...")
        chunks = self.chunker.chunk(pages)
        self._chunks = chunks
        logger.info(f"[{self.pipeline_name}] sending {len(chunks)} chunks to embedding...")

        batch_size = self.config.get("embedding", {}).get("batch_size", 32)
        all_sparse_weights = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            dense_embs = self.embedder.embed_documents(texts)
            try:
                sparse_weights = self.embedder.encode_sparse(texts)
            except (AttributeError, NotImplementedError):
                sparse_weights = [{} for _ in texts]

            for chunk, emb, sw in zip(batch, dense_embs, sparse_weights):
                chunk.embedding = emb.tolist()
                chunk.sparse_weights = sw
            all_sparse_weights.extend(sparse_weights)

        self.store.upsert_chunks(chunks)

        bm25 = BM25Store(
            k1=self.sparse_cfg.get("k1", 1.5),
            b=self.sparse_cfg.get("b", 0.75),
        )
        bm25.build(chunks)
        bm25.save(self.bm25_path)
        self._bm25_store = bm25

        bge_sparse = BGESparseStore()
        bge_sparse.build(chunks, all_sparse_weights)
        bge_sparse.save(self.bge_sparse_path)
        self._bge_sparse_store = bge_sparse

        self._build_retriever()
        logger.info(f"[{self.pipeline_name}] Indexing complete: {len(chunks)} chunks.")

    def _load_sparse_stores(self) -> None:
        if self.bm25_path.exists():
            self._bm25_store = BM25Store.load(self.bm25_path)
        if self.bge_sparse_path.exists() and self._chunks:
            self._bge_sparse_store = BGESparseStore.load(self.bge_sparse_path, self._chunks)

    def _build_retriever(self) -> None:
        pool_size = self.colbert_cfg.get("index_pool", 30)
        self._retriever = HybridRetriever(
            chroma_store=self.store,
            embedder=self.embedder,
            bm25_store=self._bm25_store,
            bge_sparse_store=self._bge_sparse_store,
            fusion=self.ret_cfg.get("fusion", "rrf"),
            top_k=pool_size,       # take more for the ColBERT pool
            pool_size=self.ret_cfg.get("pool_size", 50),
            rrf_k=self.ret_cfg.get("rrf_k", 60),
            alpha=self.ret_cfg.get("alpha", 0.6),
        )

    def query(self, question: str) -> RAGResult:
        if self._retriever is None:
            raise RuntimeError("query() cannot be used before ingest() is called.")


        t0 = time.time()

        # 1. Hybrid retrieval (wide pool)
        pool = self._retriever.search(question)

        # 2. ColBERT reranking
        reranked = self.reranker.rerank(question, pool)

        # 3. Generation
        context = self._build_context(reranked)
        prompt = self._format_prompt(context, question)
        answer = self.llm.complete([{"role": "user", "content": prompt}])
        latency_ms = (time.time() - t0) * 1000

        results = RAGResult(
            question=question,
            answer=answer,
            retrieved_chunks=reranked,
            pipeline_name=self.pipeline_name,
            chunking_strategy=self.chunking_strategy,
            latency_ms=latency_ms,
            metadata={"pool_size": len(pool)},
        )
        if not results:
            return "No context found."
        return results
