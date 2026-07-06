"""Community detection and LLM-based summarisation for knowledge graphs.

Changelog:
- v1  : Turkish Louvain, no weights, no seed, broken chunk_map lookup
- v2  : English prompt (session 5)
- v3  : Fixed chunk_map lookup (entity names → chunk_ids via graph node attrs)
        Added resolution, random_state, weight parameters to detect()
        Backward-compatible: G=None keeps old behaviour for v1 graph pipelines
        All fallback strings in English
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class CommunityDetector:
    """Louvain (or Leiden) community detection + LLM summarisation.

    Provides the "global context" layer for Graph RAG:
    each community gets a short summary that is appended to retrieved chunks
    for broad financial questions.
    """

    def __init__(self) -> None:
        self._communities: Dict[int, List[str]] = {}   # community_id → [node_names]
        self._summaries:   Dict[int, str]       = {}   # community_id → summary text

    # ── Detection ─────────────────────────────────────────────────────────────
    def detect(
        self,
        G,
        resolution:   float = 1.0,
        weight:       Optional[str] = "weight",
        random_state: int = 42,
    ) -> Dict[int, List[str]]:
        """Run Louvain community detection on G.

        Args:
            G            : NetworkX DiGraph (converted to undirected internally)
            resolution   : Louvain resolution parameter (default 1.0).
                           Higher values → more, smaller communities.
                           Try 1.5–2.0 for tighter financial topic clusters.
            weight       : Edge attribute to use as weight ('weight' by default).
                           Pass None to treat all edges equally.
            random_state : Random seed for reproducibility (default 42).

        Returns:
            {community_id: [node_name, ...]}
        """
        try:
            import community as community_louvain
        except ImportError:
            raise ImportError(
                "python-louvain not installed: pip install python-louvain"
            )
        import networkx as nx

        G_undirected = G.to_undirected()
        if G_undirected.number_of_nodes() == 0:
            return {}

        partition = community_louvain.best_partition(
            G_undirected,
            weight=weight,
            resolution=resolution,
            random_state=random_state,
        )

        communities: Dict[int, List[str]] = {}
        for node, comm_id in partition.items():
            communities.setdefault(comm_id, []).append(node)

        # Drop trivial singleton communities (isolated nodes)
        communities = {
            cid: nodes
            for cid, nodes in communities.items()
            if len(nodes) >= 2
        }

        self._communities = communities
        logger.info(
            f"[community] Louvain (resolution={resolution}, seed={random_state}): "
            f"{len(communities)} communities (≥2 nodes) detected."
        )
        return communities

    # ── Summarisation ──────────────────────────────────────────────────────────
    def summarize_all(
        self,
        llm,
        chunk_map: Dict[str, str],
        G=None,
    ) -> Dict[int, str]:
        """Generate LLM summaries for every community.

        Args:
            llm       : LLMClient
            chunk_map : {chunk_id → chunk_text}  (keys are chunk IDs, not entity names)
            G         : NetworkX graph with node attr 'chunk_ids' (graph_builder_v2).
                        When provided, entity node names are resolved to chunk IDs so
                        actual document text is used as summarisation context.
                        Pass None for backward compatibility with v1 graph builder.

        Returns:
            {community_id: summary_text}
        """
        if not self._communities:
            logger.warning("[community] No communities — call detect() first.")
            return {}

        n_with_text = 0
        for comm_id, nodes in self._communities.items():
            summary, had_text = self._summarize_community(
                comm_id, nodes, llm, chunk_map, G=G
            )
            self._summaries[comm_id] = summary
            if had_text:
                n_with_text += 1

        logger.info(
            f"[community] {len(self._summaries)} summaries generated "
            f"({n_with_text} with document text, "
            f"{len(self._summaries) - n_with_text} entity-list fallback)."
        )
        return self._summaries

    def _summarize_community(
        self,
        comm_id: int,
        nodes:   List[str],
        llm,
        chunk_map: Dict[str, str],
        G=None,
    ):
        """Generate summary for one community.

        Returns:
            (summary_text: str, had_text: bool)
        """
        context_parts: List[str] = []
        char_budget = 1500
        seen_chunks: set = set()

        for node in nodes[:20]:
            # ── Resolve entity node → chunk_ids via graph node attributes ──
            chunk_ids: List[str] = []
            if G is not None and node in G:
                chunk_ids = G.nodes[node].get("chunk_ids", [])

            for cid in chunk_ids:
                if cid in seen_chunks:
                    continue
                if cid not in chunk_map:
                    continue
                seen_chunks.add(cid)
                text = chunk_map[cid][:200]
                context_parts.append(text)
                char_budget -= len(text)
                if char_budget <= 0:
                    break

            if char_budget <= 0:
                break

        if not context_parts:
            # Fallback: entity list only — no LLM call needed
            fallback = "Community {}: ".format(comm_id) + ", ".join(nodes[:10])
            return fallback, False

        context = "\n".join(context_parts)
        prompt = (
            "Summarize the following entity community from the Akbank 2025 Earnings Report "
            "in 2-3 sentences.\n"
            f"Community entities: {', '.join(nodes[:15])}\n"
            f"Relevant context:\n{context}\n\n"
            "Write a short, informative English summary:"
        )

        try:
            summary = llm.complete([{"role": "user", "content": prompt}])
            return summary, True
        except Exception as e:
            logger.warning(f"[community] Community {comm_id} summarisation failed: {e}")
            fallback = "Community {}: ".format(comm_id) + ", ".join(nodes[:10])
            return fallback, False

    # ── Retrieval ──────────────────────────────────────────────────────────────
    def get_relevant_summaries(
        self, query_entities: List[str], top_k: int = 3
    ) -> List[str]:
        """Return summaries of communities most overlapping with query_entities."""
        if not self._summaries or not self._communities:
            return []

        query_set = set(e.lower() for e in query_entities)
        scored: List[tuple] = []

        for comm_id, nodes in self._communities.items():
            node_set = set(n.lower() for n in nodes)
            overlap = len(query_set & node_set)
            if overlap > 0 and comm_id in self._summaries:
                scored.append((overlap, comm_id))

        scored.sort(key=lambda x: -x[0])
        return [self._summaries[cid] for _, cid in scored[:top_k]]

    # ── Persistence ────────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "communities": {str(k): v for k, v in self._communities.items()},
            "summaries":   {str(k): v for k, v in self._summaries.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"[community] Saved: {path}")

    @classmethod
    def load(cls, path: str | Path) -> "CommunityDetector":
        detector = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        detector._communities = {
            int(k): v for k, v in data.get("communities", {}).items()
        }
        detector._summaries = {
            int(k): v for k, v in data.get("summaries", {}).items()
        }
        logger.info(
            f"[community] Loaded: {path} "
            f"({len(detector._communities)} communities)"
        )
        return detector
