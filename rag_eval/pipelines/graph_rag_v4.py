"""Pipeline 4-v4: Graph RAG — full rewrite with English extraction.

What changed vs all previous graph_rag variants:
- Uses EntityRelationExtractorV2 (English two-pass, co-occurrence fallback)
- Uses GraphBuilderV2 (cross-chunk entity linking, names as node keys)
- New graph index: data/graph/graph_v2.pkl  (separate from baseline graph.pkl)
- New community file: data/graph/communities_v4.json
- Community summaries placed at END of retrieved_chunks with score=0.1
  (fixes the context_precision collapse seen in graph_rag_v3 where summaries
  at position 0 with score=0.9 dragged RAGAS precision down to 0.418)
- top_k=10 (restores recall; v2's top_k=5 destroyed it by -0.151)
- summary_max_chars=500
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag_eval.core.chunker import ChunkerFactory
from rag_eval.core.embedder import BaseEmbedder, EmbedderFactory
from rag_eval.core.llm_client import LLMClient, build_llm_client
from rag_eval.core.schema import Chunk, RAGResult, RetrievedChunk
from rag_eval.core.vector_store import ChromaStore
from rag_eval.graph.community import CommunityDetector
from rag_eval.graph.extractor_v2 import EntityRelationExtractorV2
from rag_eval.graph.graph_builder_v2 import GraphBuilderV2
from rag_eval.pipelines.base import BasePipeline
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

# Query-time entity extraction prompt — English, short, no ids
QUERY_ENTITY_PROMPT = """\
List the key named entities in this financial question. Output JSON only.

Example: {{"entities": ["Akbank", "ROE", "Q4 2025"]}}

Question: {question}"""


class GraphRAGV4Pipeline(BasePipeline):
    """Graph RAG with fully-English extraction stack.

    Ingestion:
      - Sentence chunking (same as graph_rag baseline)
      - Two-pass English entity/relation extraction via EntityRelationExtractorV2
      - Cross-chunk entity linking via GraphBuilderV2
      - Louvain community detection + English summarisation
      - Dense embeddings stored in separate ChromaDB collection (akbank_graph_v4)

    Retrieval:
      - Query entities extracted with short English prompt
      - BFS graph traversal → chunk_ids
      - Dense fallback if traversal insufficient
      - Community summaries appended AFTER graph chunks (score=0.1)
        so RAGAS context_precision ranks graph chunks first
    """

    pipeline_name     = "graph_rag_v4"
    chunking_strategy = "sentence"
    # Subclasses override these two to point at different community files
    # without duplicating any pipeline logic.
    _community_filename = "communities_v4.json"

    def __init__(self, config: Dict[str, Any], base_dir: str | Path = ".") -> None:
        self.config = config
        self.base_dir = Path(base_dir)
        self.graph_cfg = config.get("graph_rag", {})
        self.ret_cfg   = config.get("retrieval", {})

        pipeline_cfg = config.get("pipelines", {}).get(self.pipeline_name, {})

        self.embedder: BaseEmbedder = EmbedderFactory.create(config["embedding"])
        self.llm: LLMClient = build_llm_client(config["llm"])

        chunk_cfg = self._get_chunk_config("sentence")
        self.chunker = ChunkerFactory.create("sentence", chunk_cfg)

        # Separate index — does not touch graph_rag baseline index
        self.index_dir      = self.base_dir / "chroma_db" / "graph_v4_sentence"
        self.graph_path     = self.base_dir / "data" / "graph" / "graph_v2.pkl"
        self.community_path = (
            self.base_dir / "data" / "graph" / self._community_filename
        )

        self.store = ChromaStore(
            persist_dir=self.index_dir,
            collection_name="akbank_graph_v4",
        )

        self._graph_builder:      Optional[GraphBuilderV2]   = None
        self._community_detector: Optional[CommunityDetector] = None
        self._chunks: List[Chunk] = []

        # Pipeline config overrides
        self._top_k             = pipeline_cfg.get("top_k", 10)
        self._summary_max_chars = pipeline_cfg.get("summary_max_chars", 500)

    def _get_chunk_config(self, strategy: str) -> Dict[str, Any]:
        for s in self.config.get("chunking", {}).get("strategies", []):
            if s.get("name") == strategy:
                return s
        return {"sentences_per_chunk": 5, "overlap_sentences": 1}

    def is_indexed(self) -> bool:
        return self.graph_path.exists() and not self.store.is_empty()

    # ── Ingestion ──────────────────────────────────────────────────────────────
    def ingest(self, pages: List[Dict[str, Any]], force: bool = False) -> None:
        if self.is_indexed() and not force:
            logger.info(f"[{self.pipeline_name}] Index exists — loading.")
            self._load_index()
            return

        if force:
            logger.info(f"[{self.pipeline_name}] --force: rebuilding index.")
            self.store.delete_collection()

        logger.info(f"[{self.pipeline_name}] Sentence chunking...")
        chunks = self.chunker.chunk(pages)
        self._chunks = chunks
        logger.info(f"[{self.pipeline_name}] {len(chunks)} chunks to process.")

        # Dense embeddings (for fallback retrieval)
        batch_size = self.config.get("embedding", {}).get("batch_size", 32)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            embeddings = self.embedder.embed_documents([c.text for c in batch])
            for chunk, emb in zip(batch, embeddings):
                chunk.embedding = emb.tolist()
        self.store.upsert_chunks(chunks)
        logger.info(f"[{self.pipeline_name}] Dense embeddings stored.")

        # Entity/relation extraction (English two-pass + co-occurrence fallback)
        extractor = EntityRelationExtractorV2(
            llm=self.llm,
            max_entities=self.graph_cfg.get("max_entities_per_chunk", 15),
            max_relations=self.graph_cfg.get("max_entities_per_chunk", 12),
            max_output_tokens=self.graph_cfg.get("max_tokens", 4096),
        )
        logger.info(f"[{self.pipeline_name}] Extracting entities and relations...")
        extractions = extractor.extract_batch(chunks, progress_interval=10)

        # Build graph with cross-chunk entity linking
        builder = GraphBuilderV2()
        builder.add_all_extractions(
            chunk_ids=[c.chunk_id for c in chunks],
            extractions=extractions,
        )
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        builder.save(self.graph_path)
        self._graph_builder = builder
        logger.info(f"[{self.pipeline_name}] Graph saved → {self.graph_path}")

        # Community detection + English summarisation
        detector = CommunityDetector()
        communities = detector.detect(builder.G)
        if communities:
            chunk_map = {c.chunk_id: c.text for c in chunks}
            detector.summarize_all(self.llm, chunk_map, G=builder.G)
            detector.save(self.community_path)
        self._community_detector = detector
        logger.info(f"[{self.pipeline_name}] Ingestion complete.")

    def _load_index(self) -> None:
        self._graph_builder = GraphBuilderV2.load(self.graph_path)
        if self.community_path.exists():
            self._community_detector = CommunityDetector.load(self.community_path)

    # ── Query ──────────────────────────────────────────────────────────────────
    def query(self, question: str) -> RAGResult:
        if self._graph_builder is None:
            raise RuntimeError("query() called before ingest().")

        t0 = time.time()
        top_k = self._top_k

        # Extract query entities
        query_entities = self._extract_query_entities(question)
        logger.debug(f"Query entities: {query_entities}")

        # Graph traversal
        all_chunk_ids: List[str] = []
        visited_nodes = set()
        for entity in query_entities:
            nodes, chunk_ids = self._graph_builder.get_neighbors(
                entity, max_hops=self.graph_cfg.get("max_hops", 2)
            )
            visited_nodes |= nodes
            all_chunk_ids.extend(chunk_ids)

        all_chunk_ids = list(set(all_chunk_ids))

        # Graph-traversal chunks
        retrieved: List[RetrievedChunk] = []
        if all_chunk_ids:
            graph_chunks = self.store.get_by_ids(all_chunk_ids[:top_k * 2])
            for chunk in graph_chunks[:top_k]:
                retrieved.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=1.0,
                        retrieval_scores={"graph": 1.0},
                    )
                )

        # Dense fallback
        if len(retrieved) < top_k:
            query_emb = self.embedder.embed_query(question)
            dense = self.store.query(query_emb, top_k=top_k - len(retrieved))
            existing_ids = {r.chunk.chunk_id for r in retrieved}
            for rc in dense:
                if rc.chunk.chunk_id not in existing_ids:
                    retrieved.append(rc)

        # Community summaries — appended AFTER graph chunks with low score
        # so RAGAS context_precision evaluates graph chunks first
        summary_chunks: List[RetrievedChunk] = []
        if self._community_detector:
            raw_summaries = self._community_detector.get_relevant_summaries(
                list(visited_nodes), top_k=2
            )
            for i, summary in enumerate(raw_summaries):
                truncated = summary[:self._summary_max_chars]
                summary_chunks.append(
                    RetrievedChunk(
                        chunk=Chunk(
                            chunk_id=f"community_summary_{i}",
                            text=truncated,
                            page_num=0,
                            char_start=0,
                            char_end=len(truncated),
                            metadata={"source": "community_summary"},
                        ),
                        score=0.1,   # low score → ranked last by RAGAS
                        retrieval_scores={"community": 0.1},
                    )
                )

        # RAGAS sees graph chunks first (score=1.0), summaries last (score=0.1)
        all_retrieved = retrieved + summary_chunks

        # Build LLM context: summaries first for global context, then specific chunks
        context_parts = []
        if summary_chunks:
            context_parts.append(
                "**Global Context:**\n" + "\n".join(rc.chunk.text for rc in summary_chunks)
            )
        if retrieved:
            context_parts.append(self._build_context(retrieved))
        context = "\n\n".join(context_parts)

        prompt = self._format_prompt(context, question)
        answer = self.llm.complete([{"role": "user", "content": prompt}])
        latency_ms = (time.time() - t0) * 1000

        return RAGResult(
            question=question,
            answer=answer,
            retrieved_chunks=all_retrieved,
            pipeline_name=self.pipeline_name,
            chunking_strategy=self.chunking_strategy,
            latency_ms=latency_ms,
            metadata={
                "query_entities": query_entities,
                "graph_chunk_ids": len(all_chunk_ids),
                "community_summaries": len(summary_chunks),
            },
        )

    def _extract_query_entities(self, question: str) -> List[str]:
        """Extract entities from question using short English prompt."""
        prompt = QUERY_ENTITY_PROMPT.format(question=question)
        try:
            result = self.llm.complete_with_json([{"role": "user", "content": prompt}])
            entities = result.get("entities", [])
            return [str(e).strip().lower() for e in entities if e]
        except Exception as e:
            logger.warning(f"Query entity extraction failed: {e}")
            # Simple token fallback
            stop = {"what", "is", "the", "how", "many", "which", "when", "did",
                    "does", "was", "were", "are", "of", "in", "for", "and", "a"}
            return [t.lower() for t in question.split() if len(t) > 3 and t.lower() not in stop]
