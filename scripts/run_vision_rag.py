"""CLI: runs the Vision RAG pipeline inside venv_colpali.

ColPali retrieval + llama3.2-vision image-based answer generation.
A ColPali index (data/colpali_index.pt) must already exist for retrieval.
If not, it is built automatically.

This script must be run in the venv_colpali environment:
    source venv_colpali/bin/activate
    python scripts/run_vision_rag.py

Prerequisites:
    1. Page PNGs must have been rendered:
       python scripts/ingest.py --render-images  (main venv)
    2. A ColPali index must exist (automatically ready after run_colpali.py).

Usage:
    python scripts/run_vision_rag.py
    python scripts/run_vision_rag.py --n 5 --skip-ragas   # quick test
    python scripts/run_vision_rag.py --skip-ragas          # answer generation only

    # Run RAGAS from existing answers (does not regenerate answers):
    python scripts/run_vision_rag.py --answers-from results/run_<ts>/vision_rag_answers.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.schema import Chunk, EvaluationResult, RAGResult, RetrievedChunk
from rag_eval.evaluation.ragas_runner import RAGASRunner
from rag_eval.evaluation.reporter import Reporter
from rag_eval.qa_generation.generator import QAGenerator
from rag_eval.utils.config import load_config
from rag_eval.utils.logging import get_logger

logger = get_logger("run_vision_rag")


def load_rag_results(answers_path: Path, pipeline_name: str = "vision_rag") -> List[RAGResult]:
    """Reconstructs RAGResult objects from a vision_rag_answers.jsonl file."""
    results = []
    with open(answers_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            contexts = data.get("contexts", [])
            pages = data.get("context_pages", [])
            retrieved_chunks = [
                RetrievedChunk(
                    chunk=Chunk(
                        chunk_id=f"loaded_{i}",
                        text=ctx,
                        page_num=pages[i] if i < len(pages) else 0,
                        char_start=0,
                        char_end=len(ctx),
                    ),
                    score=0.0,
                )
                for i, ctx in enumerate(contexts)
            ]
            results.append(RAGResult(
                question=data["question"],
                answer=data["answer"],
                retrieved_chunks=retrieved_chunks,
                pipeline_name=data.get("pipeline_name", pipeline_name),
                chunking_strategy="page",
                latency_ms=data.get("latency_ms", 0.0),
            ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision RAG pipeline evaluation")
    parser.add_argument("--config", default="configs/colpali.yaml")
    parser.add_argument("--vision-model", default=None,
                        help="Override config vision_llm.model (e.g. qwen3-vl:8b, gemma4)")
    parser.add_argument("--qa", default="data/qa_dataset/qa_filtered.jsonl")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--force", action="store_true", help="Rebuild the ColPali index")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--answers-from",
        default=None,
        metavar="JSONL",
        help="Load from an existing vision_rag_answers.jsonl file — skip answer generation",
    )
    args = parser.parse_args()

    config_path = ROOT / args.config
    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)
    config = load_config(config_path)

    if args.vision_model:
        config.setdefault("vision_llm", {})["model"] = args.vision_model

    vision_model = config.get("vision_llm", {}).get("model", "llama3.2-vision:latest")
    logger.info(f"Vision LLM: {vision_model}")

    # QA dataset (ground truth is always required for RAGAS)
    qa_path = ROOT / args.qa
    if not qa_path.exists():
        logger.error(f"QA file not found: {qa_path}")
        sys.exit(1)
    qa_pairs = QAGenerator.load(qa_path)
    if args.n:
        qa_pairs = qa_pairs[: args.n]
    logger.info(f"QA dataset loaded: {len(qa_pairs)} questions")

    # ── Mode A: RAGAS from existing answers ──────────────────────────────────
    if args.answers_from:
        answers_path = Path(args.answers_from)
        if not answers_path.is_absolute():
            answers_path = ROOT / answers_path
        if not answers_path.exists():
            logger.error(f"Answer file not found: {answers_path}")
            sys.exit(1)

        logger.info(f"Loading existing answers: {answers_path}")
        rag_results = load_rag_results(answers_path)
        if args.n:
            rag_results = rag_results[: args.n]
        logger.info(f"{len(rag_results)} answers loaded — skipping answer generation.")

    # ── Mode B: full run ──────────────────────────────────────────────────────
    else:
        from rag_eval.core.pdf_loader import PDFLoader
        from rag_eval.pipelines.vision_rag import VisionRAGPipeline

        pdf_path = ROOT / config["document"]["path"]
        image_dir = ROOT / "data" / "processed" / "images"
        pages_dir = ROOT / "data" / "processed" / "pages"

        loader = PDFLoader(
            pdf_path=pdf_path,
            image_dir=image_dir,
            pages_dir=pages_dir,
            dpi=config.get("colpali", {}).get("dpi", 150),
        )
        pages = loader.load_pages()
        logger.info(f"PDF loaded: {len(pages)} pages")

        if not list(image_dir.glob("page_*.png")):
            logger.error(
                "Page PNG images not found.\n"
                "Run in the main venv: python scripts/ingest.py --render-images"
            )
            sys.exit(1)

        pipeline = VisionRAGPipeline(config=config, base_dir=ROOT)
        if args.force or not pipeline.is_indexed():
            pipeline.ingest(pages, force=args.force)
        else:
            logger.info("Loading existing ColPali index...")
            pipeline.ingest(pages)

        if pipeline._retriever is None:
            logger.error("ColPali retriever could not be initialized.")
            sys.exit(1)

        top_k = pipeline.colpali_cfg.get("top_k_pages", 5)
        logger.info(f"\nAnswer generation starting: {len(qa_pairs)} questions...")
        logger.info(f"({top_k} page images will be sent to {vision_model} for each question)")
        rag_results = []
        for i, qa in enumerate(qa_pairs):
            try:
                result = pipeline.query(qa.question)
                rag_results.append(result)
                if (i + 1) % 10 == 0 or (i + 1) == len(qa_pairs):
                    logger.info(f"  {i + 1}/{len(qa_pairs)} — latency: {result.latency_ms:.0f}ms")
            except Exception as e:
                logger.error(f"  Question {i + 1} failed: {e}", exc_info=True)

        logger.info(f"Answer generation complete: {len(rag_results)}/{len(qa_pairs)}")
        if not rag_results:
            logger.error("No answers could be generated.")
            sys.exit(1)

    # ── Reporting ─────────────────────────────────────────────────────────────
    reporter = Reporter(output_dir=ROOT / args.output_dir)
    eval_results: dict = {}

    if not args.skip_ragas:
        logger.info("\nRAGAS evaluation starting...")
        ragas_runner = RAGASRunner(config=config)
        eval_results["vision_rag"] = ragas_runner.evaluate(
            rag_results=rag_results,
            qa_pairs=qa_pairs[: len(rag_results)],
            pipeline_name="vision_rag",
        )
    else:
        mean_lat = sum(r.latency_ms for r in rag_results) / len(rag_results)
        eval_results["vision_rag"] = EvaluationResult(
            pipeline_name="vision_rag",
            chunking_strategy="page",
            metrics={},
            per_question=[],
            n_questions=len(rag_results),
            mean_latency_ms=mean_lat,
        )

    reporter.save_all(eval_results)
    reporter.save_per_question(eval_results)

    if not args.answers_from:
        answers_path = reporter.run_dir / "vision_rag_answers.jsonl"
        with open(answers_path, "w", encoding="utf-8") as f:
            for r in rag_results:
                f.write(json.dumps({
                    "question": r.question,
                    "answer": r.answer,
                    "contexts": r.contexts,
                    "context_pages": r.context_pages,
                    "latency_ms": r.latency_ms,
                    "pipeline_name": r.pipeline_name,
                    "images_used": r.metadata.get("images_used", 0),
                }, ensure_ascii=False) + "\n")
        logger.info(f"Raw answers saved: {answers_path}")

    logger.info(f"\nVision RAG evaluation complete -> {reporter.run_dir}")
    logger.info("\n" + "=" * 60)
    for name, result in eval_results.items():
        metric_str = (
            ", ".join(f"{k}={v:.3f}" for k, v in result.metrics.items())
            or "RAGAS skipped"
        )
        logger.info(f"{name:30s} | latency={result.mean_latency_ms:.0f}ms | {metric_str}")

    logger.info(
        f"\nNext step — to merge with the main report:\n"
        f"  python scripts/merge_colpali.py "
        f"--colpali-run {reporter.run_dir} "
        f"--main-run results/run_20260421_171355"
    )


if __name__ == "__main__":
    main()
