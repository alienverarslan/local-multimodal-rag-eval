"""Evaluation harness — runs all pipelines and collects the results."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from rag_eval.core.schema import QAPair, RAGResult
from rag_eval.pipelines.base import BasePipeline
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class EvaluationHarness:
    """Runs pipelines against the QA dataset and collects RAGResult lists.

    Usage::

        harness = EvaluationHarness(pipelines=[naive, hybrid, ...])
        all_results = harness.run(qa_pairs)
        # all_results: {pipeline_name: List[RAGResult]}
    """

    def __init__(
        self,
        pipelines: List[BasePipeline],
        pages: Optional[List[Dict[str, Any]]] = None,
        force: bool = False,
    ) -> None:
        self.pipelines = pipelines
        self.pages = pages
        self.force = force

    def run(
        self, qa_pairs: List[QAPair]
    ) -> Dict[str, List[RAGResult]]:
        """Runs all pipelines over the QA list.

        Args:
            qa_pairs: Evaluation questions

        Returns:
            {pipeline_name: [RAGResult, ...]}
        """
        all_results: Dict[str, List[RAGResult]] = {}

        for pipeline in self.pipelines:
            name = pipeline.pipeline_name
            logger.info(f"\n{'='*60}")
            logger.info(f"Pipeline: {name}")
            logger.info(f"{'='*60}")

            # Index (idempotent; rebuild with force=True)
            if self.pages is not None:
                pipeline.ingest(self.pages, force=self.force)
            elif not pipeline.is_indexed():
                logger.warning(f"[{name}] pages=None and no index! Skipping.")
                continue

            # Run the questions
            results = self._run_pipeline(pipeline, qa_pairs)
            all_results[name] = results

            mean_latency = sum(r.latency_ms for r in results) / max(len(results), 1)
            logger.info(
                f"[{name}] Completed: {len(results)} questions, "
                f"mean latency: {mean_latency:.0f} ms"
            )

        return all_results

    def _run_pipeline(
        self,
        pipeline: BasePipeline,
        qa_pairs: List[QAPair],
    ) -> List[RAGResult]:
        results: List[RAGResult] = []
        for i, pair in enumerate(qa_pairs, start=1):
            try:
                result = pipeline.query(pair.question)
                results.append(result)
                if i % 10 == 0:
                    logger.info(
                        f"  [{pipeline.pipeline_name}] {i}/{len(qa_pairs)} questions completed"
                    )
            except Exception as e:
                logger.error(f"  Question {i} failed: {e}")
                # Add an empty result — don't block evaluation
                from rag_eval.core.schema import RAGResult
                results.append(
                    RAGResult(
                        question=pair.question,
                        answer="[ERROR]",
                        retrieved_chunks=[],
                        pipeline_name=pipeline.pipeline_name,
                        chunking_strategy=pipeline.chunking_strategy,
                        latency_ms=0.0,
                        metadata={"error": str(e)},
                    )
                )
        return results
