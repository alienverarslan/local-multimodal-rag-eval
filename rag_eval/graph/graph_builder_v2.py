"""Cross-chunk knowledge graph builder for financial documents.

Key improvements over graph_builder.py (v1):
- Entity identity = normalised name (lowercase, stripped).
  Same entity mentioned in multiple chunks becomes one node that
  accumulates all chunk_id references → fixes 94% isolated-node problem.
- Relations use subject/predicate/object with exact names — no id indirection.
- CO_OCCURS edges (from extractor_v2 fallback) are stored with weight
  proportional to co-occurrence frequency across chunks.
- Semantic relation edges (LLM-extracted) are stored with weight=1.0
  and boosted by +1 each time the same triple appears in another chunk.
- save/load use pickle (same as v1 for compatibility).
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore


class GraphBuilderV2:
    """Builds a NetworkX DiGraph from v2 extraction results.

    Node attributes:
        type      : entity type (ORG, METRIC, ...)
        chunk_ids : list of chunk IDs that mention this entity
        display   : canonical display name (first seen, preserves case)

    Edge attributes:
        predicate  : relation type (HAS_VALUE, CO_OCCURS, ...)
        weight     : number of chunks where this edge was observed
        chunk_ids  : list of chunk IDs that produced this edge
        semantic   : True for LLM-extracted edges, False for co-occurrence
    """

    def __init__(self) -> None:
        if nx is None:
            raise ImportError("networkx not installed: pip install networkx")
        self.G: nx.DiGraph = nx.DiGraph()

    # ── Core API ───────────────────────────────────────────────────────────────
    def add_extraction(self, chunk_id: str, extraction: Dict[str, Any]) -> None:
        """Integrate one chunk's extraction result into the graph.

        Args:
            chunk_id   : unique chunk identifier
            extraction : dict with "entities" and "relations" lists from extractor_v2
        """
        entities  = extraction.get("entities", [])
        relations = extraction.get("relations", [])
        is_cooc   = extraction.get("cooccurrence", False)

        # Step 1: add / update entity nodes
        name_to_norm: Dict[str, str] = {}  # display_name → normalised key
        for ent in entities:
            name  = str(ent.get("name", "")).strip()
            etype = str(ent.get("type", "UNKNOWN")).strip().upper()
            if not name:
                continue
            norm = self._normalise(name)
            name_to_norm[name] = norm

            if norm not in self.G:
                self.G.add_node(
                    norm,
                    display=name,
                    type=etype,
                    chunk_ids=[chunk_id],
                )
            else:
                # Accumulate chunk references; keep existing type if more specific
                node = self.G.nodes[norm]
                if chunk_id not in node["chunk_ids"]:
                    node["chunk_ids"].append(chunk_id)
                if node.get("type") in ("UNKNOWN", "") and etype not in ("UNKNOWN", ""):
                    node["type"] = etype

        # Step 2: add / update relation edges
        for rel in relations:
            subj_name = str(rel.get("subject", "")).strip()
            pred      = str(rel.get("predicate", "")).strip().upper()
            obj_name  = str(rel.get("object",  "")).strip()
            if not subj_name or not pred or not obj_name:
                continue

            subj_norm = self._normalise(subj_name)
            obj_norm  = self._normalise(obj_name)

            # Ensure nodes exist even if not in entity list
            # (shouldn't happen after validation in extractor_v2, but be safe)
            for norm, display, etype in [
                (subj_norm, subj_name, "UNKNOWN"),
                (obj_norm,  obj_name,  "UNKNOWN"),
            ]:
                if norm not in self.G:
                    self.G.add_node(norm, display=display, type=etype, chunk_ids=[chunk_id])
                elif chunk_id not in self.G.nodes[norm]["chunk_ids"]:
                    self.G.nodes[norm]["chunk_ids"].append(chunk_id)

            semantic = not is_cooc

            if self.G.has_edge(subj_norm, obj_norm):
                edge = self.G[subj_norm][obj_norm]
                edge["weight"] = edge.get("weight", 1.0) + 1.0
                if chunk_id not in edge.get("chunk_ids", []):
                    edge.setdefault("chunk_ids", []).append(chunk_id)
                # Upgrade co-occurrence edge to semantic if LLM now confirms it
                if semantic:
                    edge["semantic"] = True
                    edge["predicate"] = pred  # prefer most recent LLM predicate
            else:
                self.G.add_edge(
                    subj_norm, obj_norm,
                    predicate=pred,
                    weight=1.0,
                    chunk_ids=[chunk_id],
                    semantic=semantic,
                )

    def add_all_extractions(
        self,
        chunk_ids: List[str],
        extractions: List[Dict[str, Any]],
    ) -> None:
        """Process all chunk extractions and log summary statistics."""
        for chunk_id, extraction in zip(chunk_ids, extractions):
            self.add_extraction(chunk_id, extraction)

        stats = self.stats()
        logger.info(
            f"[graph_builder_v2] Graph built: "
            f"{stats['nodes']} nodes, {stats['edges']} edges "
            f"({stats['semantic_edges']} semantic, {stats['cooc_edges']} co-occurrence) | "
            f"{stats['isolated_nodes']} isolated nodes "
            f"({stats['isolated_pct']:.0f}%)"
        )

    # ── Retrieval ──────────────────────────────────────────────────────────────
    def get_neighbors(
        self,
        entity_name: str,
        max_hops: int = 2,
    ) -> Tuple[Set[str], List[str]]:
        """BFS from entity_name up to max_hops; returns (visited_nodes, chunk_ids).

        Tries exact normalised match first; falls back to substring search.
        """
        start_norm = self._normalise(entity_name)

        # Find matching node(s) — exact match or substring
        start_nodes: List[str] = []
        if start_norm in self.G:
            start_nodes.append(start_norm)
        else:
            # Partial match: entity name appears in a node key
            for node in self.G.nodes():
                if start_norm in node or node in start_norm:
                    start_nodes.append(node)

        if not start_nodes:
            return set(), []

        visited: Set[str] = set()
        frontier = set(start_nodes)
        for _ in range(max_hops):
            next_frontier: Set[str] = set()
            for node in frontier:
                if node in visited:
                    continue
                visited.add(node)
                # Both in-neighbours and out-neighbours for undirected traversal
                next_frontier |= (set(self.G.successors(node)) |
                                   set(self.G.predecessors(node)))
            frontier = next_frontier - visited

        # Collect all chunk_ids from visited nodes
        chunk_ids: List[str] = []
        for node in visited:
            chunk_ids.extend(self.G.nodes[node].get("chunk_ids", []))

        return visited, list(set(chunk_ids))

    # ── Persistence ────────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.G, f)
        logger.info(f"[graph_builder_v2] Graph saved: {path}")

    @classmethod
    def load(cls, path: str | Path) -> "GraphBuilderV2":
        builder = cls.__new__(cls)
        if nx is None:
            raise ImportError("networkx not installed")
        with open(path, "rb") as f:
            builder.G = pickle.load(f)
        logger.info(
            f"[graph_builder_v2] Graph loaded: {path} "
            f"({builder.G.number_of_nodes()} nodes, {builder.G.number_of_edges()} edges)"
        )
        return builder

    # ── Stats ──────────────────────────────────────────────────────────────────
    def stats(self) -> Dict[str, Any]:
        n_nodes = self.G.number_of_nodes()
        n_edges = self.G.number_of_edges()
        isolated = [n for n in self.G.nodes() if self.G.degree(n) == 0]
        semantic  = sum(1 for _, _, d in self.G.edges(data=True) if d.get("semantic"))
        cooc      = n_edges - semantic
        return {
            "nodes": n_nodes,
            "edges": n_edges,
            "semantic_edges": semantic,
            "cooc_edges": cooc,
            "isolated_nodes": len(isolated),
            "isolated_pct": (len(isolated) / n_nodes * 100) if n_nodes else 0,
        }

    # ── Helpers ────────────────────────────────────────────────────────────────
    @staticmethod
    def _normalise(name: str) -> str:
        """Canonical node key: lowercase, stripped, trailing punctuation removed."""
        return name.lower().strip().rstrip(".,;:")
