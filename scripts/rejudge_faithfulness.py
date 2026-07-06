"""Re-score faithfulness (decontaminated statement generator ON vs OFF) on saved answers.

The decontaminated generator fixes the artifact where RAGAS imports the QUESTION's
framing (attributions / qualifiers) into the claim and the NLI step then rejects it,
dropping faithfulness to 0 even for correct, grounded answers. See ragas_runner.
_decontaminate_faithfulness and scripts/diag_faithfulness.py.

Reports faithfulness OFF vs ON, overall and by QA modality, per pipeline. No regeneration.

Usage:
    python scripts/rejudge_faithfulness.py \
        --answers results/run_20260606_001720/vision_rag_answers.jsonl \
        --qa data/qa_dataset/qa_opus_validated.jsonl --judge qwen3:14b \
        [--pipeline vision_rag] [--n N] [--out results/faith_corrected.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.evaluation.ragas_runner import RAGASRunner
from rag_eval.core.schema import QAPair
from rag_eval.utils.config import load_config


def load_modality(qa_path: Path) -> dict:
    m = {}
    for line in open(qa_path, encoding="utf-8"):
        d = json.loads(line)
        m[d.get("question") or d.get("user_input")] = d.get("modality", "unknown")
    return m


def load_answers(path: Path):
    """answers JSONL → {pipeline: [rows]}. Handles both run_eval and vision answer schemas."""
    by_p = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        p = r.get("pipeline_name", "unknown")
        by_p.setdefault(p, []).append(r)
    return by_p


def to_results(rows):
    rag, qa = [], []
    for r in rows:
        rag.append(SimpleNamespace(
            question=r["question"], answer=r["answer"], contexts=r.get("contexts", []),
            pipeline_name=r.get("pipeline_name", "unknown"),
            chunking_strategy=r.get("chunking_strategy", "unknown"),
            latency_ms=r.get("latency_ms", 0.0)))
        qa.append(QAPair(question=r["question"],
                         ground_truth=r.get("ground_truth", r.get("reference", "")),
                         source_pages=[], question_type="factoid"))
    return rag, qa


def by_modality(per_question, modality):
    buckets, allv = {}, []
    for rec in per_question:
        f = rec.get("faithfulness")
        if f is None or (isinstance(f, float) and math.isnan(f)):
            continue
        mod = modality.get(rec.get("user_input", ""), "unknown")
        buckets.setdefault(mod, []).append(f)
        allv.append(f)
    out = {m: round(sum(v) / len(v), 3) for m, v in buckets.items()}
    out["ALL"] = round(sum(allv) / len(allv), 3) if allv else float("nan")
    out["_n"] = len(allv)
    return out


def faith_map(per_question):
    return {r.get("user_input", ""): r.get("faithfulness") for r in per_question}


def make_runner(judge, decontaminate):
    config = load_config(ROOT / "configs/default.yaml")
    ev = config.setdefault("evaluation", {})
    ev["metrics"] = ["faithfulness"]
    ev["batch_size"] = 1
    ev["faithfulness_decontaminate"] = decontaminate
    ev.setdefault("ragas_llm", {}).update(
        provider="ollama", model=judge, reasoning=False,
        api_base="http://127.0.0.1:11434")
    return RAGASRunner(config=config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--qa", default="data/qa_dataset/qa_opus_validated.jsonl")
    ap.add_argument("--judge", default="qwen3:14b")
    ap.add_argument("--pipeline", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default="results/faith_corrected.json")
    args = ap.parse_args()

    modality = load_modality(ROOT / args.qa)
    by_p = load_answers(ROOT / args.answers)
    if args.pipeline:
        by_p = {k: v for k, v in by_p.items() if k in set(args.pipeline)}

    runner_off = make_runner(args.judge, decontaminate=False)
    runner_on = make_runner(args.judge, decontaminate=True)

    report = {}
    for pname, rows in by_p.items():
        if args.n:
            rows = rows[: args.n]
        print(f"\n### {pname} ({len(rows)} Q) — scoring OFF then ON ...", flush=True)
        rag, qa = to_results(rows)
        pq_off = runner_off.evaluate(rag, qa, pipeline_name=f"{pname}_off").per_question
        pq_on = runner_on.evaluate(rag, qa, pipeline_name=f"{pname}_on").per_question
        off = by_modality(pq_off, modality)
        on = by_modality(pq_on, modality)
        fo, fn = faith_map(pq_off), faith_map(pq_on)
        per_q = [{"modality": modality.get(r["question"], "unknown"),
                  "off": fo.get(r["question"]), "on": fn.get(r["question"]),
                  "answer": r["answer"], "question": r["question"]} for r in rows]
        report[pname] = {"off": off, "on": on, "per_question": per_q}
        print(f"  {'modality':10s} {'OFF':>7s} {'ON':>7s} {'delta':>7s}")
        for m in ["text", "table", "chart", "ALL"]:
            if m in off and m in on:
                print(f"  {m:10s} {off[m]:7.3f} {on[m]:7.3f} {on[m]-off[m]:+7.3f}")
        print(f"  (n scored: off={off.get('_n')}, on={on.get('_n')})")

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"judge": args.judge, "report": report}, open(outp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\nSaved → {outp}")


if __name__ == "__main__":
    main()
