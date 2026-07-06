"""CLI: merges ColPali results with the main RAGAS report.

Run after run_colpali.py completes. This script:
  1. Reads metrics.json from the ColPali run directory
  2. Reads metrics.json from the main run directory (e.g. run_20260421_171355)
  3. Adds the colpali_rag row to the main results
  4. Writes the merged report to a new run directory

Usage:
    python scripts/merge_colpali.py \\
        --colpali-run results/run_<colpali_ts> \\
        --main-run results/run_20260421_171355

    # To set the output directory:
    python scripts/merge_colpali.py \\
        --colpali-run results/run_<colpali_ts> \\
        --main-run results/run_20260421_171355 \\
        --output-dir results

    # To use 'latest' for both runs (for testing):
    python scripts/merge_colpali.py \\
        --colpali-run results/latest \\
        --main-run results/run_20260421_171355
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.schema import EvaluationResult
from rag_eval.evaluation.reporter import Reporter
from rag_eval.utils.logging import get_logger

logger = get_logger("merge_colpali")


def load_metrics(run_dir: Path) -> dict:
    """Loads metrics.json from a run directory."""
    path = run_dir / "metrics.json"
    if not path.exists():
        logger.error(f"metrics.json not found: {path}")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_per_question(run_dir: Path) -> list:
    """Loads per_question_results.jsonl from a run directory (empty list if missing)."""
    path = run_dir / "per_question_results.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def metrics_to_eval_result(name: str, data: dict, per_q_rows: list) -> EvaluationResult:
    """Converts a metrics.json entry into an EvaluationResult object."""
    pipeline_per_q = [r for r in per_q_rows if r.get("_pipeline") == name]
    return EvaluationResult(
        pipeline_name=data.get("pipeline_name", name),
        chunking_strategy=data.get("chunking_strategy", "unknown"),
        metrics=data.get("metrics", {}),
        per_question=pipeline_per_q,
        n_questions=data.get("n_questions", 0),
        mean_latency_ms=data.get("mean_latency_ms", 0.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge ColPali results with the main RAGAS report"
    )
    parser.add_argument(
        "--colpali-run",
        required=True,
        help="ColPali run directory (output of run_colpali.py)",
    )
    parser.add_argument(
        "--main-run",
        required=True,
        help="Main pipeline run directory (results of the 4 pipelines)",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Parent directory to write the merged report (default: results/)",
    )
    args = parser.parse_args()

    colpali_run_dir = Path(args.colpali_run)
    main_run_dir = Path(args.main_run)

    # Resolve relative paths against ROOT
    if not colpali_run_dir.is_absolute():
        colpali_run_dir = ROOT / colpali_run_dir
    if not main_run_dir.is_absolute():
        main_run_dir = ROOT / main_run_dir

    if not colpali_run_dir.exists():
        logger.error(f"ColPali run directory not found: {colpali_run_dir}")
        sys.exit(1)
    if not main_run_dir.exists():
        logger.error(f"Main run directory not found: {main_run_dir}")
        sys.exit(1)

    logger.info(f"ColPali run: {colpali_run_dir}")
    logger.info(f"Main run:    {main_run_dir}")

    # Load metrics
    colpali_metrics = load_metrics(colpali_run_dir)
    main_metrics = load_metrics(main_run_dir)

    # Load per-question data
    colpali_per_q = load_per_question(colpali_run_dir)
    main_per_q = load_per_question(main_run_dir)

    # Find pipelines to add: anything in the colpali run but not in the main run
    new_pipelines = [k for k in colpali_metrics if k not in main_metrics]
    if not new_pipelines:
        # All already present — overwrite anyway
        new_pipelines = list(colpali_metrics.keys())
        logger.warning(
            f"All pipelines already present in the main run — will be overwritten: {new_pipelines}"
        )
    logger.info(f"Pipelines to add: {new_pipelines}")

    # Merge: main pipelines + new pipelines
    merged_metrics = dict(main_metrics)
    for name in colpali_metrics:
        merged_metrics[name] = colpali_metrics[name]

    merged_per_q = list(main_per_q) + colpali_per_q

    # Convert to EvaluationResult objects
    eval_results: dict[str, EvaluationResult] = {}
    for name, data in merged_metrics.items():
        eval_results[name] = metrics_to_eval_result(name, data, merged_per_q)

    # Write to a new run directory
    reporter = Reporter(output_dir=ROOT / args.output_dir)
    reporter.save_all(eval_results)

    if merged_per_q:
        reporter.save_per_question(eval_results)

    logger.info(f"\nMerged report -> {reporter.run_dir}")
    logger.info("\n" + "=" * 65)
    logger.info(f"{'Pipeline':<30} {'Chunking':<12} {'Precision':>9} {'Recall':>9} {'Latency':>10}")
    logger.info("-" * 65)
    for name, result in eval_results.items():
        prec = result.metrics.get("context_precision", float("nan"))
        rec = result.metrics.get("context_recall", float("nan"))
        lat = result.mean_latency_ms
        logger.info(f"{name:<30} {result.chunking_strategy:<12} {prec:>9.3f} {rec:>9.3f} {lat:>9.0f}ms")


if __name__ == "__main__":
    main()
