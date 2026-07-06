"""RAGAS metric computation engine."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from rag_eval.core.schema import EvaluationResult, QAPair, RAGResult
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


# RAGAS metric names -> class names to import
METRIC_MAP = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "AnswerRelevancy",
    "context_precision": "ContextPrecision",
    "context_recall": "ContextRecall",
    "answer_correctness": "AnswerCorrectness",
}


class RAGASRunner:
    """Takes a RAGResult + QAPair list and computes RAGAS metrics.

    RAGAS expects a LangChain-compatible LLM and embedding object.
    This class adapts litellm/OpenAI-based objects to be RAGAS-compatible.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.eval_cfg = config.get("evaluation", {})
        self.metric_names = self.eval_cfg.get(
            "metrics",
            ["faithfulness", "answer_relevancy", "context_precision",
             "context_recall", "answer_correctness"],
        )
        self.batch_size = self.eval_cfg.get("batch_size", 5)

    def evaluate(
        self,
        rag_results: List[RAGResult],
        qa_pairs: List[QAPair],
        pipeline_name: Optional[str] = None,
    ) -> EvaluationResult:
        """Runs a RAGAS evaluation.

        Args:
            rag_results: Pipeline outputs
            qa_pairs: Ground-truth question-answer pairs
            pipeline_name: Pipeline name for reporting

        Returns:
            EvaluationResult
        """
        try:
            from ragas import evaluate
            from ragas import EvaluationDataset
            from ragas.metrics import (
                Faithfulness, AnswerRelevancy,
                ContextPrecision, ContextRecall, AnswerCorrectness,
            )
        except ImportError:
            raise ImportError("ragas not installed: pip install ragas")

        name = pipeline_name or (rag_results[0].pipeline_name if rag_results else "unknown")
        chunking = rag_results[0].chunking_strategy if rag_results else "unknown"
        mean_latency = (
            sum(r.latency_ms for r in rag_results) / len(rag_results)
            if rag_results else 0.0
        )

        # Build the RAGAS dataset
        dataset_rows = []
        for result, pair in zip(rag_results, qa_pairs):
            contexts = result.contexts
            if not contexts:
                contexts = [""]
            dataset_rows.append({
                "user_input": result.question,
                "retrieved_contexts": contexts,
                "response": result.answer,
                "reference": pair.ground_truth,
            })

        try:
            dataset = EvaluationDataset.from_list(dataset_rows)
        except Exception as e:
            logger.error(f"Could not build RAGAS dataset: {e}")
            return self._empty_result(name, chunking, mean_latency, len(rag_results))

        # Select the metrics
        metric_objects = self._build_metrics()

        # LLM and embedding configuration
        llm, embeddings = self._build_ragas_llm_embeddings()

        # Wrap LangChain objects in RAGAS wrappers
        try:
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper
            if llm is not None:
                llm = LangchainLLMWrapper(llm)
            if embeddings is not None:
                embeddings = LangchainEmbeddingsWrapper(embeddings)
        except ImportError:
            pass  # Older RAGAS version — wrapper not needed

        # Assign LLM/embeddings to the metrics
        for metric in metric_objects:
            if hasattr(metric, "llm") and llm is not None:
                metric.llm = llm
            if hasattr(metric, "embeddings") and embeddings is not None:
                metric.embeddings = embeddings

        logger.info(f"[RAGAS] {name} evaluation starting ({len(dataset_rows)} questions)...")

        try:
            result_ds = evaluate(
                dataset=dataset,
                metrics=metric_objects,
                batch_size=self.batch_size,
                raise_exceptions=False,
            )
            scores = result_ds.to_pandas()

            # Mean metrics
            metrics_dict: Dict[str, float] = {}
            for metric_name in self.metric_names:
                col = self._ragas_col_name(metric_name)
                if col in scores.columns:
                    metrics_dict[metric_name] = float(scores[col].mean())
                else:
                    metrics_dict[metric_name] = 0.0

            # Per-question details
            per_question = scores.to_dict(orient="records")

            logger.info(
                f"[RAGAS] {name} completed: "
                + ", ".join(f"{k}={v:.3f}" for k, v in metrics_dict.items())
            )

            return EvaluationResult(
                pipeline_name=name,
                chunking_strategy=chunking,
                metrics=metrics_dict,
                per_question=per_question,
                n_questions=len(rag_results),
                mean_latency_ms=mean_latency,
            )

        except Exception as e:
            logger.error(f"[RAGAS] Evaluation failed ({name}): {e}")
            return self._empty_result(name, chunking, mean_latency, len(rag_results))

    def _build_metrics(self):
        from ragas.metrics import (
            Faithfulness, AnswerRelevancy,
            ContextPrecision, ContextRecall, AnswerCorrectness,
        )
        name_to_cls = {
            "faithfulness": Faithfulness,
            "answer_relevancy": AnswerRelevancy,
            "context_precision": ContextPrecision,
            "context_recall": ContextRecall,
            "answer_correctness": AnswerCorrectness,
        }
        return [name_to_cls[m]() for m in self.metric_names if m in name_to_cls]

    def _build_ragas_llm_embeddings(self):
        """Builds RAGAS-compatible LangChain LLM and embedding objects."""
        ragas_llm_cfg = self.eval_cfg.get("ragas_llm", {})
        ragas_emb_cfg = self.eval_cfg.get("ragas_embeddings", {})

        provider = ragas_llm_cfg.get("provider", "openai")
        model = ragas_llm_cfg.get("model", "gpt-4o-mini")
        emb_provider = ragas_emb_cfg.get("provider", "openai")
        emb_model = ragas_emb_cfg.get("model", "text-embedding-3-small")

        llm = None
        embeddings = None

        try:
            if provider == "openai":
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(model=model, temperature=0)
            elif provider == "anthropic":
                from langchain_anthropic import ChatAnthropic
                llm = ChatAnthropic(model=model, temperature=0)
            elif provider == "ollama":
                from langchain_ollama import ChatOllama
                api_base = ragas_llm_cfg.get("api_base", "http://127.0.0.1:11434")
                # num_ctx raised: table contexts + the RAGAS prompt can exceed the default
                # window (usually 4096) and truncate the judge input -> parse errors.
                base_kwargs = dict(
                    model=model, temperature=0, base_url=api_base,
                    timeout=600, num_predict=2048, num_ctx=8192,
                )
                # format="json" can make the model ECHO the schema on complex nested schemas
                # (answer_correctness's ClassificationWithReason). It can be disabled via
                # evaluation.ragas_llm.format: null in the config.
                fmt = ragas_llm_cfg.get("format", "json")
                if fmt:
                    base_kwargs["format"] = fmt
                # Thinking models (qwen3/qwen3.5) as judge: disable thinking at the API level
                # (/no_think cannot be injected into RAGAS internal prompts). Default: off.
                reasoning = ragas_llm_cfg.get("reasoning", False)
                try:
                    llm = ChatOllama(reasoning=reasoning, **base_kwargs)
                    logger.info(f"[RAGAS] ChatOllama judge: {model} (reasoning={reasoning})")
                except Exception as e:
                    logger.warning(
                        f"ChatOllama reasoning={reasoning} not supported ({e}); "
                        "continuing without disabling thinking."
                    )
                    llm = ChatOllama(**base_kwargs)
            else:
                logger.warning(f"Unknown RAGAS LLM provider: {provider}, trying OpenAI.")
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        except Exception as e:
            logger.warning(f"Could not build RAGAS LLM: {e}. Falling back to default.")

        try:
            if emb_provider == "openai":
                from langchain_openai import OpenAIEmbeddings
                embeddings = OpenAIEmbeddings(model=emb_model)
            elif emb_provider == "ollama":
                from langchain_ollama import OllamaEmbeddings
                embeddings = OllamaEmbeddings(model=emb_model, base_url="http://127.0.0.1:11434")
        except Exception as e:
            logger.warning(f"Could not build RAGAS embeddings: {e}.")

        return llm, embeddings

    @staticmethod
    def _ragas_col_name(metric_name: str) -> str:
        """Returns the RAGAS DataFrame column name."""
        return metric_name

    @staticmethod
    def _empty_result(
        name: str, chunking: str, latency: float, n: int
    ) -> EvaluationResult:
        return EvaluationResult(
            pipeline_name=name,
            chunking_strategy=chunking,
            metrics={},
            per_question=[],
            n_questions=n,
            mean_latency_ms=latency,
        )
