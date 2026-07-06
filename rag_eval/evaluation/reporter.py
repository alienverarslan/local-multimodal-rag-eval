"""Reports evaluation results as JSON, CSV, and Markdown."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from rag_eval.core.schema import EvaluationResult
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

METRIC_DISPLAY = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
}


class Reporter:
    """Generates comparative reports."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / f"run_{ts}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # "latest" symlink (junction on Windows)
        latest = self.output_dir / "latest"
        if latest.exists() or latest.is_symlink():
            try:
                latest.unlink()
            except Exception:
                pass
        try:
            latest.symlink_to(self.run_dir, target_is_directory=True)
        except Exception:
            pass  # may lack symlink permission on Windows

        logger.info(f"Report directory: {self.run_dir}")

    def save_all(self, results: Dict[str, EvaluationResult]) -> None:
        """Saves all formats."""
        self.save_json(results)
        self.save_csv(results)
        md = self.generate_markdown(results)
        md_path = self.run_dir / "report.md"
        md_path.write_text(md, encoding="utf-8")
        logger.info(f"Markdown report: {md_path}")

    def save_json(self, results: Dict[str, EvaluationResult]) -> Path:
        path = self.run_dir / "metrics.json"
        data = {
            name: {
                "pipeline_name": r.pipeline_name,
                "chunking_strategy": r.chunking_strategy,
                "metrics": r.metrics,
                "n_questions": r.n_questions,
                "mean_latency_ms": r.mean_latency_ms,
            }
            for name, r in results.items()
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"JSON metrics: {path}")
        return path

    def save_csv(self, results: Dict[str, EvaluationResult]) -> Path:
        path = self.run_dir / "metrics.csv"
        all_metrics = sorted(
            set(k for r in results.values() for k in r.metrics.keys())
        )

        lines = ["Pipeline,Chunking," + ",".join(all_metrics) + ",Latency(ms)"]
        for name, r in results.items():
            metric_vals = [f"{r.metrics.get(m, 0):.4f}" for m in all_metrics]
            lines.append(
                f"{r.pipeline_name},{r.chunking_strategy},"
                + ",".join(metric_vals)
                + f",{r.mean_latency_ms:.0f}"
            )

        path.write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"CSV metrics: {path}")
        return path

    def save_per_question(self, results: Dict[str, EvaluationResult]) -> Path:
        path = self.run_dir / "per_question_results.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for name, r in results.items():
                for row in r.per_question:
                    row["_pipeline"] = name
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

    def generate_markdown(self, results: Dict[str, EvaluationResult]) -> str:
        if not results:
            return "# No results\n"

        all_metrics = sorted(
            set(k for r in results.values() for k in r.metrics.keys())
        )
        metric_headers = [METRIC_DISPLAY.get(m, m) for m in all_metrics]

        lines = [
            "# Akbank 2024 RAG Architecture Comparison Report",
            f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "\n## Summary Table\n",
            "| Pipeline | Chunking | "
            + " | ".join(metric_headers)
            + " | Latency (ms) |",
            "|" + "|".join(["-" * 15] * (len(all_metrics) + 3)) + "|",
        ]

        for name, r in results.items():
            metric_cells = [
                f"{r.metrics.get(m, 0):.3f}" for m in all_metrics
            ]
            lines.append(
                f"| {r.pipeline_name} | {r.chunking_strategy} | "
                + " | ".join(metric_cells)
                + f" | {r.mean_latency_ms:.0f} |"
            )

        # Best pipeline
        best_overall = self._best_pipeline(results, all_metrics)
        if best_overall:
            lines.append(f"\n**Best overall performance:** `{best_overall}`\n")

        # Per-pipeline notes
        lines.append("\n## Pipeline Details\n")
        for name, r in results.items():
            lines.append(f"### {r.pipeline_name}")
            lines.append(f"- Chunking: `{r.chunking_strategy}`")
            lines.append(f"- Question count: {r.n_questions}")
            lines.append(f"- Mean latency: {r.mean_latency_ms:.0f} ms")
            for m, v in r.metrics.items():
                display = METRIC_DISPLAY.get(m, m)
                lines.append(f"- {display}: **{v:.3f}**")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _best_pipeline(
        results: Dict[str, EvaluationResult], all_metrics: List[str]
    ) -> Optional[str]:
        if not results or not all_metrics:
            return None
        scores = {}
        for name, r in results.items():
            if r.metrics:
                scores[name] = sum(r.metrics.get(m, 0) for m in all_metrics) / len(all_metrics)
        return max(scores, key=scores.get) if scores else None
