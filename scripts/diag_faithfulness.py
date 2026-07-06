"""Instrument RAGAS Faithfulness internals: dump generated statements + NLI verdicts
(with the judge's own `reason`) for specific samples, to find why faithfulness=0
even when the value is verbatim in the context.

Usage:
    python scripts/diag_faithfulness.py --answers results/run_20260606_001720/vision_rag_answers.jsonl --judge qwen3:14b
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.evaluation.ragas_runner import RAGASRunner
from rag_eval.utils.config import load_config

# substrings to pick the diagnostic samples
PICK = ["5-year CDS", "CAR (without forbearances)", "gross reserves"]


async def run(faith, row):
    from ragas.metrics._faithfulness import NLIStatementInput
    stmts_out = await faith._create_statements(row, callbacks=[])
    statements = stmts_out.statements
    print(f"\n{'='*70}\nQ: {row['user_input']}")
    print(f"A: {row['response']!r}")
    print(f"STATEMENTS ({len(statements)}):")
    for s in statements:
        print(f"   - {s}")
    if not statements:
        print("   <none> -> faithfulness = nan")
        return
    verdicts = await faith._create_verdicts(row, statements, callbacks=[])
    print("VERDICTS:")
    for v in verdicts.statements:
        print(f"   [{v.verdict}] {v.statement}")
        print(f"        reason: {v.reason}")
    score = faith._compute_score(verdicts)
    print(f"SCORE: {score}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--judge", default="qwen3:14b")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(ROOT / args.answers, encoding="utf-8")]

    config = load_config(ROOT / "configs/default.yaml")
    rl = config.setdefault("evaluation", {}).setdefault("ragas_llm", {})
    rl.update(provider="ollama", model=args.judge, reasoning=False,
              api_base="http://127.0.0.1:11434")

    runner = RAGASRunner(config=config)
    llm, _ = runner._build_ragas_llm_embeddings()
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics._faithfulness import Faithfulness
    faith = Faithfulness()
    faith.llm = LangchainLLMWrapper(llm)

    picked = []
    for sub in PICK:
        for r in rows:
            if sub.lower() in r["question"].lower():
                picked.append(r)
                break

    for r in picked:
        row = {"user_input": r["question"], "response": r["answer"],
               "retrieved_contexts": r.get("contexts", [])}
        asyncio.run(run(faith, row))


if __name__ == "__main__":
    main()
