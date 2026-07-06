"""Regenerate community detection and summaries without full re-ingestion.

Loads an existing GraphBuilderV2 graph (.pkl) and ChromaDB chunk store,
re-runs community detection with configurable parameters, summarises with
the LLM, and writes the result to a new communities JSON file.

Usage examples:
    # Step 1 – bug-fixed v4 communities (same Louvain defaults):
    python scripts/regen_communities.py --graph graph_v2 --out communities_v4.json

    # Step 2a – Louvain resolution=1.5:
    python scripts/regen_communities.py --graph graph_v2 --out communities_louvain_r15.json --resolution 1.5

    # Step 2b – Louvain resolution=2.0:
    python scripts/regen_communities.py --graph graph_v2 --out communities_louvain_r20.json --resolution 2.0

    # Step 2c – Louvain resolution=1.5, no edge weights:
    python scripts/regen_communities.py --graph graph_v2 --out communities_louvain_r15_noweight.json --resolution 1.5 --no-weight

    # Step 3 – Leiden (requires: pip install leidenalg igraph):
    python scripts/regen_communities.py --graph graph_v2 --out communities_leiden.json --algorithm leiden --resolution 0.5

    # Quick inspection (skip LLM summarisation):
    python scripts/regen_communities.py --graph graph_v2 --out /tmp/test.json --no-summarise
"""
from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.llm_client import build_llm_client
from rag_eval.core.vector_store import ChromaStore
from rag_eval.graph.community import CommunityDetector
from rag_eval.graph.graph_builder_v2 import GraphBuilderV2
from rag_eval.utils.config import load_config
from rag_eval.utils.logging import get_logger

logger = get_logger("regen_communities")

GRAPH_PATHS = {
    "graph_v2": ROOT / "data" / "graph" / "graph_v2.pkl",
}

STORE_CONFIG = {
    "graph_v2": {
        "persist_dir":      ROOT / "chroma_db" / "graph_v4_sentence",
        "collection_name":  "akbank_graph_v4",
    },
}


def run_leiden(G, resolution: float, random_state: int) -> "CommunityDetector":
    """Run Leiden algorithm via leidenalg + igraph."""
    try:
        import igraph as ig
        import leidenalg
    except ImportError:
        raise ImportError(
            "Leiden requires: pip install leidenalg igraph"
        )
    import networkx as nx

    G_undirected = G.to_undirected()
    nodes = list(G_undirected.nodes())
    node_index = {n: i for i, n in enumerate(nodes)}

    edges = [
        (node_index[u], node_index[v])
        for u, v in G_undirected.edges()
    ]
    weights = [
        float(G_undirected[u][v].get("weight", 1.0))
        for u, v in G_undirected.edges()
    ]

    ig_graph = ig.Graph(n=len(nodes), edges=edges)
    ig_graph.es["weight"] = weights

    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=ig_graph.es["weight"],
        resolution_parameter=resolution,
        seed=random_state,
    )

    detector = CommunityDetector()
    communities: dict = {}
    for comm_id, member_indices in enumerate(partition):
        member_names = [nodes[i] for i in member_indices]
        if len(member_names) >= 2:
            communities[comm_id] = member_names

    detector._communities = communities
    logger.info(
        f"[leiden] resolution={resolution}, seed={random_state}: "
        f"{len(communities)} communities (≥2 nodes)."
    )
    return detector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate community detection + summaries"
    )
    parser.add_argument(
        "--graph",
        default="graph_v2",
        choices=list(GRAPH_PATHS.keys()),
        help="Which graph pickle to load",
    )
    parser.add_argument(
        "--out",
        default="communities_v4.json",
        help="Output filename (relative to data/graph/)",
    )
    parser.add_argument(
        "--algorithm",
        choices=["louvain", "leiden"],
        default="louvain",
        help="Community detection algorithm",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=1.0,
        help="Resolution parameter (higher = more, smaller communities)",
    )
    parser.add_argument(
        "--no-weight",
        action="store_true",
        help="Ignore edge weights during community detection",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--no-summarise",
        action="store_true",
        help="Skip LLM summarisation (inspect communities only)",
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Config file path",
    )
    args = parser.parse_args()

    config = load_config(ROOT / args.config)
    out_path = ROOT / "data" / "graph" / args.out

    # ── Load graph ─────────────────────────────────────────────────────────────
    graph_path = GRAPH_PATHS[args.graph]
    if not graph_path.exists():
        logger.error(f"Graph not found: {graph_path}")
        sys.exit(1)

    logger.info(f"Loading graph: {graph_path}")
    builder = GraphBuilderV2.load(graph_path)
    stats = builder.stats()
    logger.info(
        f"Graph: {stats['nodes']} nodes, {stats['edges']} edges "
        f"({stats['semantic_edges']} semantic, {stats['cooc_edges']} co-occurrence) "
        f"| {stats['isolated_nodes']} isolated ({stats['isolated_pct']:.0f}%)"
    )

    # ── Load chunks from ChromaDB ───────────────────────────────────────────────
    store_cfg = STORE_CONFIG[args.graph]
    logger.info(f"Loading chunks from ChromaDB: {store_cfg['collection_name']}")
    store = ChromaStore(
        persist_dir=store_cfg["persist_dir"],
        collection_name=store_cfg["collection_name"],
    )

    # Collect all chunk_ids referenced by graph nodes
    all_chunk_ids: list = []
    for _, node_data in builder.G.nodes(data=True):
        for cid in node_data.get("chunk_ids", []):
            all_chunk_ids.append(cid)
    all_chunk_ids = list(set(all_chunk_ids))
    logger.info(f"Fetching {len(all_chunk_ids)} unique chunk IDs from ChromaDB…")

    graph_chunks = store.get_by_ids(all_chunk_ids)
    chunk_map = {c.chunk_id: c.text for c in graph_chunks}
    logger.info(f"chunk_map built: {len(chunk_map)} chunks.")

    # ── Community detection ────────────────────────────────────────────────────
    weight_param = None if args.no_weight else "weight"

    if args.algorithm == "leiden":
        logger.info(
            f"Running Leiden (resolution={args.resolution}, seed={args.seed})"
        )
        detector = run_leiden(builder.G, args.resolution, args.seed)
    else:
        logger.info(
            f"Running Louvain (resolution={args.resolution}, "
            f"weight={weight_param!r}, seed={args.seed})"
        )
        detector = CommunityDetector()
        detector.detect(
            builder.G,
            resolution=args.resolution,
            weight=weight_param,
            random_state=args.seed,
        )

    # Print community size distribution
    sizes = sorted(
        (len(v), k) for k, v in detector._communities.items()
    )
    logger.info("Community size distribution:")
    for size, cid in sizes:
        nodes_preview = ", ".join(detector._communities[cid][:6])
        logger.info(f"  comm_{cid:3d}: {size:3d} nodes  [{nodes_preview}...]")

    # ── Graph quality metrics (no LLM required) ────────────────────────────────
    import networkx as nx
    G_und = builder.G.to_undirected()
    community_sets = [set(nodes) for nodes in detector._communities.values()]
    # nx.modularity requires a complete partition — add uncovered nodes as singletons
    covered_nodes = {n for s in community_sets for n in s}
    for node in G_und.nodes():
        if node not in covered_nodes:
            community_sets.append({node})
    modularity = nx.algorithms.community.quality.modularity(
        G_und, community_sets, weight="weight"
    )
    # Intra-community edge ratio: fraction of edges whose both endpoints share a community
    node_to_comm = {
        node: cid
        for cid, nodes in detector._communities.items()
        for node in nodes
    }
    intra = sum(
        1 for u, v in G_und.edges()
        if node_to_comm.get(u) is not None
        and node_to_comm.get(u) == node_to_comm.get(v)
    )
    total_edges = G_und.number_of_edges()
    intra_ratio = intra / total_edges if total_edges else 0
    total_nodes  = builder.G.number_of_nodes()
    covered      = sum(len(v) for v in detector._communities.values())
    logger.info(
        f"\nGraph quality metrics:"
        f"\n  Modularity (Q)          : {modularity:.4f}  "
        f"(higher = better-separated communities; >0.3 good, >0.5 excellent)"
        f"\n  Intra-community edges   : {intra}/{total_edges} = {intra_ratio:.1%}"
        f"\n  Node coverage           : {covered}/{total_nodes} = {covered/total_nodes:.1%}"
        f"\n  Communities             : {len(detector._communities)}"
        f"\n  Avg community size      : {covered/len(detector._communities):.1f} nodes"
    )

    # ── Summarisation ──────────────────────────────────────────────────────────
    if not args.no_summarise:
        llm = build_llm_client(config["llm"])
        logger.info("Generating LLM summaries…")
        detector.summarize_all(llm, chunk_map, G=builder.G)
    else:
        logger.info("Skipping LLM summarisation (--no-summarise).")

    # ── Save ───────────────────────────────────────────────────────────────────
    detector.save(out_path)
    logger.info(f"Done → {out_path}")

    # Print summaries for quick inspection
    logger.info("\nSummary preview:")
    for cid, summary in list(detector._summaries.items())[:5]:
        logger.info(f"  comm_{cid}: {summary[:120]}")


if __name__ == "__main__":
    main()
