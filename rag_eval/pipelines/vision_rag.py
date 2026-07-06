"""Pipeline 6: Vision RAG — ColPali retrieval + llama3.2-vision image-based answers.

Retrieval is identical to ColPali RAG (MaxSim on PaliGemma patch embeddings).
Answer generation sends the retrieved page *images* directly to llama3.2-vision
instead of passing extracted text to gemma4.

This measures whether a vision LLM reading the actual page layout outperforms
pipelines that depend on fitz's imperfect text extraction.

Note: RAGAS still uses extracted page text as `retrieved_contexts` so that
      context_precision and context_recall remain comparable across pipelines.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

from rag_eval.core.schema import RAGResult
from rag_eval.pipelines.colpali_rag import ColPaliRAGPipeline
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

VISION_PROMPT = """You are reading one page image from the Akbank 4Q2025 Earnings Presentation.
Answer the QUESTION using ONLY values you can directly read in this image.

Rules:
- Report the value(s) EXACTLY as printed (same digits, %, sign, unit). Do NOT calculate, derive, or compute a difference yourself.
- If the QUESTION asks how a metric CHANGED or compares two periods (e.g. 2024 vs 2025, 1Q25 vs 4Q25), report BOTH period values verbatim in the form "<value> in <period1> to <value> in <period2>". Never answer with only the difference.
- Otherwise reply with the single value only.
- One short line: no preamble, no explanation, no source attribution, no reasoning.
- If the answer is not directly readable in THIS image, reply with exactly: NOT_IN_IMAGE

QUESTION: {question}

ANSWER:"""


class VisionRAGPipeline(ColPaliRAGPipeline):
    """ColPali retrieval + llama3.2-vision direct image answer generation.

    Inherits all ingest/retrieval logic from ColPaliRAGPipeline.
    Only query() is overridden to pass page images to a vision LLM.
    """

    pipeline_name = "vision_rag"

    def __init__(self, config: Dict[str, Any], base_dir: str | Path = ".") -> None:
        super().__init__(config, base_dir)
        vision_cfg = config.get("vision_llm", config.get("llm", {}))
        self.vision_model = vision_cfg.get("model", "llama3.2-vision:latest")
        self.vision_api_base = vision_cfg.get("api_base", "http://127.0.0.1:11434")

    def query(self, question: str) -> RAGResult:
        if self._retriever is None:
            raise RuntimeError("query() cannot be used before ingest() is called.")

        t0 = time.time()
        top_k = self.colpali_cfg.get("top_k_pages", 5)

        # ColPali MaxSim retrieval — same as parent
        retrieved = self._retriever.search(question, top_k=top_k)

        # Collect image paths for retrieved pages
        image_paths: List[str] = []
        for rc in retrieved:
            img_path = rc.chunk.metadata.get("image_path", "")
            if img_path and Path(img_path).exists():
                image_paths.append(img_path)

        if not image_paths:
            logger.warning(
                f"[{self.pipeline_name}] No images found — "
                "falling back to text-based answer."
            )
            # Fallback to text-based answer (parent behaviour)
            context = self._build_context(retrieved)
            prompt = self._format_prompt(context, question)
            answer = self.llm.complete([{"role": "user", "content": prompt}])
        else:
            answer = self._vision_complete(question, image_paths)

        latency_ms = (time.time() - t0) * 1000

        return RAGResult(
            question=question,
            answer=answer,
            # retrieved_chunks carry extracted text -> used by RAGAS for ctx metrics
            retrieved_chunks=retrieved,
            pipeline_name=self.pipeline_name,
            chunking_strategy=self.chunking_strategy,
            latency_ms=latency_ms,
            metadata={
                "retrieved_pages": [r.chunk.page_num for r in retrieved],
                "images_used": len(image_paths),
            },
        )

    def _vision_complete(self, question: str, image_paths: List[str]) -> str:
        """Sends page images to llama3.2-vision one at a time (model supports 1 image/request).

        Pages are queried in ColPali rank order (highest MaxSim first).
        Returns the first answer that is not an explicit "I don't know" response.
        Falls back to the top-ranked page answer if all pages return no information.
        """
        try:
            import ollama as ollama_client
        except ImportError:
            raise ImportError("the ollama package is required: pip install ollama")

        prompt = VISION_PROMPT.format(question=question)
        # timeout=300: cap at 5 min/page — complex charts may need >120s, but true hangs run indefinitely
        client = ollama_client.Client(host=self.vision_api_base, timeout=300)

        NO_INFO_PHRASES = (
            "not_in_image", "not visible", "cannot see", "don't have", "do not have",
            "not found", "no information", "cannot find", "not available",
            "not present", "cannot determine",
        )

        first_answer: str | None = None
        for img_path in image_paths:
            try:
                # think=False: gemma4 / qwen3-vl are thinking models — keep the judge/generator
                # policy of non-thinking. Older ollama clients lack the kwarg -> fall back.
                chat_kwargs = dict(
                    model=self.vision_model,
                    messages=[{
                        "role": "user",
                        "content": prompt,
                        "images": [img_path],
                    }],
                    options={"temperature": 0.0},
                )
                try:
                    response = client.chat(think=False, **chat_kwargs)
                except TypeError:
                    response = client.chat(**chat_kwargs)
                answer = response.message.content.strip()
                if first_answer is None:
                    first_answer = answer  # keep top-ranked answer as fallback
                # Return the first page that yields an informative answer
                if not any(p in answer.lower() for p in NO_INFO_PHRASES):
                    return answer
            except Exception as e:
                logger.warning(f"[{self.pipeline_name}] Image skipped ({img_path}): {e}")

        # All pages returned "no info" — still return the top-ranked answer
        if first_answer is not None:
            return first_answer
        return "[Vision LLM: no usable answer from any retrieved page]"
