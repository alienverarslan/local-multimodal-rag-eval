"""Pipeline 5: ColPali RAG — visual page understanding + MaxSim retrieval."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag_eval.colpali.colpali_retriever import ColPaliRetriever
from rag_eval.colpali.page_encoder import ColPaliEncoder
from rag_eval.core.llm_client import LLMClient, build_llm_client
from rag_eval.core.schema import RAGResult
from rag_eval.pipelines.base import BasePipeline
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class ColPaliRAGPipeline(BasePipeline):
    """ColPali (PaliGemma)-based visual PDF retrieval pipeline.

    - Indexing: PDF pages -> PNG -> ColPali patch embeddings
    - Retrieval: query -> token embeddings -> MaxSim against all pages
    - LLM generation: over the page texts returned by retrieval
    - GPU (~8 GB VRAM) recommended; CPU fallback is slow but functional

    Note: this pipeline has no chunking concept; the unit = a PDF page.
    """

    pipeline_name = "colpali_rag"
    chunking_strategy = "page"

    def __init__(self, config: Dict[str, Any], base_dir: str | Path = ".") -> None:
        self.config = config
        self.base_dir = Path(base_dir)
        self.colpali_cfg = config.get("colpali", {})
        self.ret_cfg = config.get("retrieval", {})

        self.llm: LLMClient = build_llm_client(config["llm"])

        self.emb_path = self.base_dir / "data" / "colpali_index.pt"
        self.meta_path = self.base_dir / "data" / "colpali_metadata.json"
        self.image_dir = self.base_dir / "data" / "processed" / "images"
        self.pages_dir = self.base_dir / "data" / "processed" / "pages"

        self._encoder: Optional[ColPaliEncoder] = None
        self._retriever: Optional[ColPaliRetriever] = None
        self._pages: List[Dict[str, Any]] = []

    def is_indexed(self) -> bool:
        return self.emb_path.exists() and self.meta_path.exists()

    def _get_encoder(self) -> ColPaliEncoder:
        if self._encoder is None:
            self._encoder = ColPaliEncoder(
                model_name=self.colpali_cfg.get("model", "vidore/colpali-v1.2"),
                device=self.colpali_cfg.get("device", "cuda"),
                cpu_fallback=True,
            )
        return self._encoder

    def ingest(self, pages: List[Dict[str, Any]], force: bool = False) -> None:
        self._pages = pages

        if self.is_indexed():
            if not force:
                logger.info(f"[{self.pipeline_name}] ColPali index exists, loading.")
                self._load_retriever(pages)
                return
            logger.info(f"[{self.pipeline_name}] --force: deleting existing ColPali index.")
            self.emb_path.unlink(missing_ok=True)
            self.meta_path.unlink(missing_ok=True)

        logger.info(f"[{self.pipeline_name}] Rendering page images...")
        # Get image paths (render_pages_as_images() must have been called in ingest.py)
        image_paths = sorted(self.image_dir.glob("page_*.png"))
        if not image_paths:
            logger.warning(
                "Page images not found. "
                "First run 'python scripts/ingest.py --render-images'."
            )
            return

        image_paths_str = [str(p) for p in image_paths]

        encoder = self._get_encoder()
        batch_size = self.colpali_cfg.get("batch_size", 4)

        logger.info(f"[{self.pipeline_name}] encoding {len(image_paths_str)} pages with ColPali...")
        encoder.save_page_embeddings(
            image_paths=image_paths_str,
            output_path=self.emb_path,
            metadata_path=self.meta_path,
            batch_size=batch_size,
        )

        self._load_retriever(pages)
        logger.info(f"[{self.pipeline_name}] ColPali indexing complete.")

    def _load_retriever(self, pages: List[Dict[str, Any]]) -> None:
        encoder = self._get_encoder()

        page_embeddings = ColPaliEncoder.load_page_embeddings(self.emb_path)
        with open(self.meta_path, encoding="utf-8") as f:
            page_metadata = json.load(f)

        self._retriever = ColPaliRetriever(
            encoder=encoder,
            page_embeddings=page_embeddings,
            page_metadata=page_metadata,
            pages_text=pages,
        )

    def query(self, question: str) -> RAGResult:
        if self._retriever is None:
            raise RuntimeError("query() cannot be used before ingest() is called.")

        t0 = time.time()
        top_k = self.colpali_cfg.get("top_k_pages", 5)

        retrieved = self._retriever.search(question, top_k=top_k)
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
            metadata={"retrieved_pages": [r.chunk.page_num for r in retrieved]},
        )
