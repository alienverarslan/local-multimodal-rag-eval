"""CLI: evaluate all (or selected) pipelines against the QA dataset.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --pipeline naive_rag hybrid_rag
    python scripts/run_eval.py --qa data/qa_dataset/qa_filtered.jsonl
    python scripts/run_eval.py --n 10          # Quick test with the first 10 questions
    python scripts/run_eval.py --skip-ragas    # Skip RAGAS metrics
    python scripts/run_eval.py --force         # Rebuild indexes

    # Generate + save answers (skip RAGAS), then score with a separate judge:
    python scripts/run_eval.py --pipeline naive_rag graph_rag_v4 \
        --qa data/qa_dataset/qa_opus_validated.jsonl --skip-ragas \
        --save-answers data/answers/run1.jsonl
    # Re-score saved answers with a different judge model (without running pipelines):
    python scripts/run_eval.py --answers-from data/answers/run1.jsonl \
        --ragas-llm-model qwen2.5:14b --n 10
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.pdf_loader import PDFLoader
from rag_eval.core.schema import QAPair
from rag_eval.evaluation.harness import EvaluationHarness
from rag_eval.evaluation.ragas_runner import RAGASRunner
from rag_eval.evaluation.reporter import Reporter
from rag_eval.qa_generation.generator import QAGenerator
from rag_eval.utils.config import load_config
from rag_eval.utils.logging import get_logger

logger = get_logger("run_eval")

PIPELINE_CLASSES = {
    "naive_rag": ("rag_eval.pipelines.naive_rag", "NaiveRAGPipeline"),
    "hybrid_rag": ("rag_eval.pipelines.hybrid_rag", "HybridRAGPipeline"),
    "hybrid_colbert_rag": ("rag_eval.pipelines.hybrid_colbert_rag", "HybridColBERTRAGPipeline"),
    "graph_rag_v4": ("rag_eval.pipelines.graph_rag_v4", "GraphRAGV4Pipeline"),
    "colpali_rag": ("rag_eval.pipelines.colpali_rag", "ColPaliRAGPipeline"),
    # RETIRED (Session 8) -> archive/deprecated_pipelines/: graph_rag + graph_rag_v2/v3 (one graph
    # pipeline kept = v4), hybrid_rag_v2/v3, graph_rag_v5/v6/v7 (superseded tuning variants).
}


def import_pipeline(module_path: str, class_name: str):
    import importlib
    return getattr(importlib.import_module(module_path), class_name)


def save_answers(all_rag_results, qa_pairs, path: Path) -> None:
    """Writes the generated answers to JSONL (for RAGAS-independent re-scoring)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for pname, results in all_rag_results.items():
            for r, pair in zip(results, qa_pairs):
                f.write(json.dumps({
                    "pipeline_name": r.pipeline_name,
                    "chunking_strategy": r.chunking_strategy,
                    "question": r.question,
                    "answer": r.answer,
                    "contexts": r.contexts,
                    "ground_truth": pair.ground_truth,
                    "source_pages": pair.source_pages,
                    "question_type": pair.question_type,
                    "latency_ms": r.latency_ms,
                }, ensure_ascii=False) + "\n")
    logger.info(f"Answers saved -> {path}")


def load_answers(path: Path, n=None):
    """Reconstructs (pipeline -> [SimpleNamespace]) + (pipeline -> [QAPair]) from saved answers."""
    all_rag_results: dict = {}
    qa_by_pipeline: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p = row["pipeline_name"]
            all_rag_results.setdefault(p, [])
            qa_by_pipeline.setdefault(p, [])
            all_rag_results[p].append(SimpleNamespace(
                question=row["question"],
                answer=row["answer"],
                contexts=row.get("contexts", []),
                pipeline_name=p,
                chunking_strategy=row.get("chunking_strategy", "unknown"),
                latency_ms=row.get("latency_ms", 0.0),
            ))
            qa_by_pipeline[p].append(QAPair(
                question=row["question"],
                ground_truth=row["ground_truth"],
                source_pages=row.get("source_pages", []),
                question_type=row.get("question_type", "factoid"),
            ))
    if n:
        for p in list(all_rag_results):
            all_rag_results[p] = all_rag_results[p][:n]
            qa_by_pipeline[p] = qa_by_pipeline[p][:n]
    return all_rag_results, qa_by_pipeline


_JUDGE_METRICS = ["faithfulness", "answer_relevancy", "context_precision",
                  "context_recall", "answer_correctness"]


def export_judge_sample(eval_results, path: Path, n: int, seed: int = 42) -> None:
    """Produces a labeling-ready CSV for judge alignment.

    Each row: question, answer, ground_truth, contexts, the judge's 5 metric scores +
    empty h_<metric> columns for the human to fill + notes. With the human labels,
    judge-human agreement can be computed.
    """
    rows = [(pname, rec) for pname, res in eval_results.items() for rec in res.per_question]
    if not rows:
        logger.warning("Judge sample: per_question empty, CSV not written.")
        return
    random.Random(seed).shuffle(rows)
    if n and n < len(rows):
        rows = rows[:n]

    path.parent.mkdir(parents=True, exist_ok=True)
    header = (["pipeline", "question", "answer", "ground_truth", "contexts"]
              + _JUDGE_METRICS + [f"h_{m}" for m in _JUDGE_METRICS] + ["notes"])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for pname, rec in rows:
            ctx = rec.get("retrieved_contexts") or rec.get("contexts") or []
            if isinstance(ctx, (list, tuple)):
                ctx = "\n---\n".join(str(c) for c in ctx)
            row = [pname, rec.get("user_input", ""), rec.get("response", ""),
                   rec.get("reference", ""), ctx]
            row += [rec.get(m, "") for m in _JUDGE_METRICS]   # judge scores
            row += [""] * len(_JUDGE_METRICS)                  # human labels (empty)
            row += [""]                                        # notes
            w.writerow(row)
    logger.info(f"Judge-alignment sample written ({len(rows)} rows) -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG architecture RAGAS evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--pipeline", nargs="+",
                        choices=list(PIPELINE_CLASSES.keys()) + ["all"], default=["all"])
    parser.add_argument("--qa", default="data/qa_dataset/qa_filtered.jsonl", help="QA dataset path")
    parser.add_argument("--n", type=int, default=None, help="Number of questions to evaluate (None = all)")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip RAGAS metrics")
    parser.add_argument("--force", action="store_true", help="Rebuild indexes from scratch")
    parser.add_argument("--output-dir", default="results", help="Report output directory")
    parser.add_argument("--save-answers", default=None,
                        help="JSONL to save the generated answers (default: results/rag_answers_<ts>.jsonl)")
    parser.add_argument("--answers-from", default=None,
                        help="Re-score from saved answers (does NOT run pipelines)")
    parser.add_argument("--ragas-llm-model", default=None,
                        help="Override the RAGAS judge model (e.g. qwen3.5:9b)")
    parser.add_argument("--ragas-think", action="store_true",
                        help="Turn ON judge thinking mode (default: off). For benchmarking qwen3/qwen3.5.")
    parser.add_argument("--ragas-no-json", action="store_true",
                        help="Turn OFF format=json in the judge (to test the schema-echo issue)")
    parser.add_argument("--export-judge-sample", type=int, default=None, metavar="N",
                        help="After RAGAS, write a random N-question sample to judge_sample.csv (for judge-human alignment labeling)")
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    if args.ragas_llm_model:
        config.setdefault("evaluation", {}).setdefault("ragas_llm", {})["model"] = args.ragas_llm_model
        logger.info(f"RAGAS judge model overridden: {args.ragas_llm_model}")
    if args.ragas_think:
        config.setdefault("evaluation", {}).setdefault("ragas_llm", {})["reasoning"] = True
        logger.info("RAGAS judge thinking mode ON.")
    if args.ragas_no_json:
        config.setdefault("evaluation", {}).setdefault("ragas_llm", {})["format"] = None
        logger.info("RAGAS judge format=json OFF.")

    reporter = Reporter(output_dir=ROOT / args.output_dir)

    # ── Answer source: either load from saved or run the pipelines ──
    if args.answers_from:
        all_rag_results, qa_by_pipeline = load_answers(Path(args.answers_from), args.n)
        # Filter by --pipeline (for subset benchmarking in answers-from mode)
        if "all" not in args.pipeline:
            keep = set(args.pipeline)
            all_rag_results = {k: v for k, v in all_rag_results.items() if k in keep}
            qa_by_pipeline = {k: v for k, v in qa_by_pipeline.items() if k in keep}
        n_total = sum(len(v) for v in all_rag_results.values())
        logger.info(f"Saved answers loaded: {list(all_rag_results)} ({n_total} rows)")
    else:
        qa_path = ROOT / args.qa
        if not qa_path.exists():
            logger.error(f"QA file not found: {qa_path}")
            sys.exit(1)
        qa_pairs = QAGenerator.load(qa_path)
        if args.n:
            qa_pairs = qa_pairs[: args.n]
        logger.info(f"QA dataset loaded: {len(qa_pairs)} questions")

        pdf_path = ROOT / config["document"]["path"]
        loader = PDFLoader(
            pdf_path=pdf_path,
            image_dir=ROOT / "data" / "processed" / "images",
            pages_dir=ROOT / "data" / "processed" / "pages",
        )
        pages = loader.load_pages()

        enabled = (
            [k for k, v in config.get("pipelines", {}).items() if v.get("enabled", True)]
            if "all" in args.pipeline else args.pipeline
        )
        pipelines = []
        for name in enabled:
            if name not in PIPELINE_CLASSES:
                logger.warning(f"Unknown pipeline: {name}")
                continue
            module_path, class_name = PIPELINE_CLASSES[name]
            try:
                PipelineClass = import_pipeline(module_path, class_name)
                pipelines.append(PipelineClass(config=config, base_dir=ROOT))
                logger.info(f"Pipeline ready: {name}")
            except ImportError as e:
                logger.warning(f"[{name}] Package missing, skipping: {e}")
            except Exception as e:
                logger.error(f"[{name}] Initialization error: {e}", exc_info=True)
        if not pipelines:
            logger.error("No pipeline could be loaded.")
            sys.exit(1)

        harness = EvaluationHarness(pipelines=pipelines, pages=pages, force=args.force)
        all_rag_results = harness.run(qa_pairs)
        qa_by_pipeline = {name: qa_pairs for name in all_rag_results}

        # ALWAYS save answers (so work isn't lost even if RAGAS crashes/is cancelled)
        save_path = Path(args.save_answers) if args.save_answers else (
            ROOT / args.output_dir / f"rag_answers_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
        save_answers(all_rag_results, qa_pairs, save_path)

    # ── Scoring ──
    eval_results = {}
    if not args.skip_ragas:
        ragas_runner = RAGASRunner(config=config)
        for pipeline_name, rag_results in all_rag_results.items():
            qa = qa_by_pipeline.get(pipeline_name, [])
            logger.info(f"\nRAGAS evaluation: {pipeline_name}")
            eval_results[pipeline_name] = ragas_runner.evaluate(
                rag_results=rag_results,
                qa_pairs=qa[: len(rag_results)],
                pipeline_name=pipeline_name,
            )
    else:
        from rag_eval.core.schema import EvaluationResult
        for pipeline_name, rag_results in all_rag_results.items():
            mean_lat = sum(r.latency_ms for r in rag_results) / max(len(rag_results), 1)
            eval_results[pipeline_name] = EvaluationResult(
                pipeline_name=pipeline_name,
                chunking_strategy=rag_results[0].chunking_strategy if rag_results else "",
                metrics={}, per_question=[], n_questions=len(rag_results),
                mean_latency_ms=mean_lat,
            )

    reporter.save_all(eval_results)
    if eval_results:
        reporter.save_per_question(eval_results)
        if args.export_judge_sample:
            export_judge_sample(
                eval_results,
                reporter.run_dir / "judge_sample.csv",
                args.export_judge_sample,
            )

    logger.info(f"\nEvaluation complete -> {reporter.run_dir}")
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY TABLE")
    logger.info("=" * 60)
    for name, result in eval_results.items():
        metric_str = ", ".join(f"{k}={v:.3f}" for k, v in result.metrics.items()) or "RAGAS skipped"
        logger.info(f"{name:30s} | latency={result.mean_latency_ms:.0f}ms | {metric_str}")


if __name__ == "__main__":
    main()
