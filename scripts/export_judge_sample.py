"""Produces a judge-alignment labeling CSV from a completed RAGAS run.

Reads from per_question_results.jsonl (NO RE-SCORING), joins modality labels
from the QA file, samples N random questions, and writes a CSV ready for human
labeling. After a human fills in the h_<metric> columns, judge-human agreement
can be computed per metric.

Usage:
    python scripts/export_judge_sample.py results/run_<ts> --n 30
    python scripts/export_judge_sample.py results/latest --n 30 \
        --qa data/qa_dataset/qa_opus_validated.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["faithfulness", "answer_relevancy", "context_precision",
           "context_recall", "answer_correctness"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Judge-alignment labeling CSV generator")
    ap.add_argument("run_dir", help="results/run_<ts> directory or a per_question_results.jsonl path")
    ap.add_argument("--n", type=int, default=30, help="Number of questions to label (random sample)")
    ap.add_argument("--qa", default="data/qa_dataset/qa_opus_validated.jsonl",
                    help="QA file for modality labels")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="Output CSV (default: judge_sample.csv in the run directory)")
    args = ap.parse_args()

    p = Path(args.run_dir)
    pq = p if p.suffix == ".jsonl" else p / "per_question_results.jsonl"
    if not pq.exists():
        raise SystemExit(f"Not found: {pq}")

    # question -> modality map
    modality = {}
    qa_path = ROOT / args.qa if not Path(args.qa).is_absolute() else Path(args.qa)
    if qa_path.exists():
        with open(qa_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                modality[d.get("question", "").strip()] = d.get("modality", "")

    with open(pq, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    random.Random(args.seed).shuffle(rows)
    if args.n and args.n < len(rows):
        rows = rows[:args.n]

    out = Path(args.out) if args.out else (pq.parent / "judge_sample.csv")
    header = (["pipeline", "question", "modality", "answer", "ground_truth", "contexts"]
              + METRICS + [f"h_{m}" for m in METRICS] + ["notes"])
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            q = r.get("user_input", "")
            ctx = r.get("retrieved_contexts") or []
            if isinstance(ctx, (list, tuple)):
                ctx = "\n---\n".join(str(c) for c in ctx)
            row = [r.get("_pipeline", ""), q, modality.get(q.strip(), ""),
                   r.get("response", ""), r.get("reference", ""), ctx]
            row += [r.get(m, "") for m in METRICS]   # judge scores
            row += [""] * len(METRICS)               # human labels (empty — you fill in)
            row += [""]                              # notes
            w.writerow(row)

    print(f"Judge-alignment sample written ({len(rows)} rows) -> {out}")
    print("Labeling: enter your own judgment in each h_<metric> column (0/1 or a score), "
          "then compare against the judge score.")


if __name__ == "__main__":
    main()
