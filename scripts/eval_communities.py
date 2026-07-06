"""Lightweight community quality evaluation — no answer generation, no RAGAS.

What this does in ~3 minutes for 10 questions:
  1. Extract query entities from each question  (LLM call, ~1s each)
  2. BFS graph traversal  → chunk_ids
  3. Match communities    → summaries
  4. Report retrieval stats and community match quality

Nothing is generated or scored by RAGAS. The output lets you eye-check
whether the community partition actually helps a sample of real questions
before committing to a full 82-question + RAGAS run (~2 hours).

Usage:
    # Compare community configs head-to-head on 10 random questions:
    python scripts/eval_communities.py

    # Specific community file, more questions:
    python scripts/eval_communities.py --communities communities_louvain_r15.json --n 15

    # Side-by-side comparison of two configs:
    python scripts/eval_communities.py --communities communities_v4.json communities_louvain_r15.json communities_leiden.json --n 10

    # Skip entity extraction (use keyword fallback, faster but less accurate):
    python scripts/eval_communities.py --no-llm --n 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.llm_client import build_llm_client
from rag_eval.core.vector_store import ChromaStore
from rag_eval.graph.community import CommunityDetector
from rag_eval.graph.graph_builder_v2 import GraphBuilderV2
from rag_eval.qa_generation.generator import QAGenerator
from rag_eval.utils.config import load_config
from rag_eval.utils.logging import get_logger

logger = get_logger("eval_communities")

# Stop words for keyword fallback (no LLM)
_STOP = {
    "what", "is", "the", "how", "many", "which", "when", "did", "does",
    "was", "were", "are", "of", "in", "for", "and", "a", "an", "to",
    "by", "at", "on", "from", "with", "that", "this", "be", "has", "have",
    "its", "their", "akbank", "between", "compared", "did", "rate",
}

QUERY_ENTITY_PROMPT = """\
List the key named entities in this financial question. Output JSON only.
Example: {{"entities": ["Akbank", "ROE", "Q4 2025"]}}
Question: {question}"""


def extract_query_entities_llm(question: str, llm) -> List[str]:
    prompt = QUERY_ENTITY_PROMPT.format(question=question)
    try:
        result = llm.complete_with_json([{"role": "user", "content": prompt}])
        entities = result.get("entities", [])
        return [str(e).strip().lower() for e in entities if e]
    except Exception:
        return extract_query_entities_fallback(question)


def extract_query_entities_fallback(question: str) -> List[str]:
    return [
        t.lower() for t in question.split()
        if len(t) > 3 and t.lower() not in _STOP
    ]


def bfs_chunk_ids(
    builder: GraphBuilderV2,
    entities: List[str],
    max_hops: int = 2,
) -> Tuple[Set[str], List[str]]:
    """Replicate the BFS traversal from graph_rag_v4.query()."""
    all_chunk_ids: List[str] = []
    visited_nodes: Set[str] = set()
    for entity in entities:
        nodes, cids = builder.get_neighbors(entity, max_hops=max_hops)
        visited_nodes |= nodes
        all_chunk_ids.extend(cids)
    return visited_nodes, list(set(all_chunk_ids))


def evaluate_one_config(
    label:    str,
    detector: CommunityDetector,
    builder:  GraphBuilderV2,
    qa_pairs: list,
    llm,
    use_llm:  bool,
    max_hops: int,
    top_k:    int,
) -> Dict[str, Any]:
    """Run retrieval simulation for one community config on all qa_pairs."""
    results = []

    for qa in qa_pairs:
        question   = qa.question
        ref_answer = qa.ground_truth

        # Entity extraction
        if use_llm and llm:
            entities = extract_query_entities_llm(question, llm)
        else:
            entities = extract_query_entities_fallback(question)

        # BFS traversal
        visited_nodes, chunk_ids = bfs_chunk_ids(builder, entities, max_hops)

        # Community matching
        summaries = detector.get_relevant_summaries(list(visited_nodes), top_k=2)

        # Keyword overlap: do community summaries mention words from the reference answer?
        ref_words = set(ref_answer.lower().split()) - _STOP if ref_answer else set()
        summary_text = " ".join(summaries).lower()
        keyword_hits = sum(1 for w in ref_words if len(w) > 4 and w in summary_text)
        keyword_coverage = keyword_hits / max(len(ref_words), 1)

        results.append({
            "question":          question[:80],
            "entities":          entities,
            "chunk_ids_found":   len(chunk_ids),
            "nodes_visited":     len(visited_nodes),
            "communities_matched": len(summaries),
            "keyword_coverage":  keyword_coverage,
            "summary_preview":   summaries[0][:120] if summaries else "(none)",
        })

    n = len(results)
    return {
        "label":                  label,
        "n_questions":            n,
        "avg_chunks_retrieved":   sum(r["chunk_ids_found"]   for r in results) / n,
        "avg_nodes_visited":      sum(r["nodes_visited"]     for r in results) / n,
        "pct_community_matched":  sum(1 for r in results if r["communities_matched"] > 0) / n,
        "avg_keyword_coverage":   sum(r["keyword_coverage"]  for r in results) / n,
        "per_question":           results,
    }


def print_comparison(configs: List[Dict[str, Any]]) -> None:
    """Print side-by-side aggregate table."""
    print(f"\n{'='*80}")
    print("AGGREGATE COMPARISON")
    print(f"{'='*80}")
    header = f"{'Config':<35} {'AvgChunks':>10} {'AvgNodes':>10} {'CommMatch%':>12} {'KwCoverage':>12}"
    print(header)
    print("-" * 80)
    for c in configs:
        print(
            f"{c['label']:<35} "
            f"{c['avg_chunks_retrieved']:>10.1f} "
            f"{c['avg_nodes_visited']:>10.1f} "
            f"{c['pct_community_matched']:>11.0%} "
            f"{c['avg_keyword_coverage']:>11.1%}"
        )

    # Per-question detail for the first config (or all if only one)
    for cfg in configs:
        print(f"\n{'─'*80}")
        print(f"Per-question detail: {cfg['label']}")
        print(f"{'─'*80}")
        for r in cfg["per_question"]:
            match_flag = "✅" if r["communities_matched"] > 0 else "⬜"
            print(
                f"{match_flag} [{r['chunk_ids_found']:2d} chunks | "
                f"{r['communities_matched']} comms | "
                f"kw={r['keyword_coverage']:.0%}]  "
                f"{r['question']}"
            )
            if r["entities"]:
                print(f"     entities : {r['entities'][:6]}")
            print(f"     summary  : {r['summary_preview']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lightweight community retrieval evaluation"
    )
    parser.add_argument(
        "--communities",
        nargs="+",
        default=["communities_v4.json"],
        help="Community JSON filename(s) in data/graph/ to evaluate",
    )
    parser.add_argument(
        "--graph",
        default="graph_v2.pkl",
        help="Graph pickle filename in data/graph/",
    )
    parser.add_argument(
        "--qa",
        default="data/qa_dataset/qa_filtered.jsonl",
        help="QA dataset path",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10,
        help="Number of questions to sample (use first N)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM entity extraction, use keyword fallback (faster)",
    )
    parser.add_argument(
        "--max-hops",
        type=int,
        default=2,
        help="BFS max hops (must match pipeline config)",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )
    args = parser.parse_args()

    config   = load_config(ROOT / args.config)
    qa_path  = ROOT / args.qa
    graph_path = ROOT / "data" / "graph" / args.graph

    if not qa_path.exists():
        logger.error(f"QA file not found: {qa_path}")
        sys.exit(1)
    if not graph_path.exists():
        logger.error(f"Graph not found: {graph_path}")
        sys.exit(1)

    # Load graph
    logger.info(f"Loading graph: {graph_path.name}")
    builder = GraphBuilderV2.load(graph_path)

    # Load QA pairs
    qa_pairs = QAGenerator.load(qa_path)[: args.n]
    logger.info(f"Evaluating {len(qa_pairs)} questions")

    # LLM (optional)
    llm = None
    if not args.no_llm:
        logger.info("Loading LLM for entity extraction…")
        llm = build_llm_client(config["llm"])

    # Evaluate each community config
    all_results = []
    for comm_filename in args.communities:
        comm_path = ROOT / "data" / "graph" / comm_filename
        if not comm_path.exists():
            logger.warning(f"Community file not found, skipping: {comm_path}")
            continue

        logger.info(f"Evaluating: {comm_filename}")
        detector = CommunityDetector.load(comm_path)

        result = evaluate_one_config(
            label=comm_filename.replace("communities_", "").replace(".json", ""),
            detector=detector,
            builder=builder,
            qa_pairs=qa_pairs,
            llm=llm,
            use_llm=not args.no_llm,
            max_hops=args.max_hops,
            top_k=2,
        )
        all_results.append(result)
        logger.info(
            f"  Done: avg_chunks={result['avg_chunks_retrieved']:.1f}, "
            f"community_match={result['pct_community_matched']:.0%}, "
            f"keyword_coverage={result['avg_keyword_coverage']:.1%}"
        )

    print_comparison(all_results)


if __name__ == "__main__":
    main()
