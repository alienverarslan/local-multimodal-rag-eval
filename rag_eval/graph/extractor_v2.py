"""English two-pass entity and relation extractor for financial documents.

Lessons from smoke testing (session 5):
- Short prompts outperform long prompts with gemma4 — JSON generation
  breaks down when the prompt exceeds ~20 lines.
- Two-pass (entities first, then relations) gives 83% entity success vs
  33% for single-pass, because each task is simpler in isolation.
- Relations must use entity names directly (no id indirection) to avoid
  the varlik_N phantom-node bug that broke the original graph.
- Co-occurrence edges are added as fallback when LLM relation extraction
  returns nothing — guarantees graph connectivity.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from rag_eval.core.llm_client import LLMClient
from rag_eval.core.schema import Chunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

# ── Prompts — intentionally short; longer prompts break gemma4 JSON mode ─────

ENTITY_PROMPT = """\
Extract named entities from this financial text. Output JSON only.

Example: {{"entities": [{{"name": "Akbank", "type": "ORG"}}, {{"name": "21.5%", "type": "PERCENT"}}]}}

Types: ORG PERSON MONEY PERCENT DATE METRIC PRODUCT LOC
Rules: exact names from the text, max {max_entities}, skip page numbers and filler words.

Text:
{chunk_text}"""

RELATION_PROMPT = """\
Extract relationships between these entities from the financial text. Output JSON only.

Entities: {entity_list}

Example: {{"relations": [{{"subject": "Akbank", "predicate": "HAS_VALUE", "object": "21.5%"}}]}}

Predicates: HAS_VALUE INCREASED_TO DECREASED_TO INCREASED_BY DECREASED_BY \
MANAGES OFFERS REGULATES REPORTED ACHIEVED TARGETS COMPARED_TO PART_OF ISSUED HELD_BY

Rules: subject and object must be exact entity names listed above, max {max_relations} relations.
If no direct relations are evident in the text, return an empty list.

Text:
{chunk_text}"""

# ── JSON parsing ──────────────────────────────────────────────────────────────
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE  = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _parse_json(raw: str) -> Optional[Dict[str, Any]]:
    """Robust JSON parser: strips think blocks, fences, trailing commas."""
    text = _THINK_RE.sub("", raw).strip()
    if not text:
        return None

    # Prefer content inside ```json ... ```
    fence = _FENCE_RE.search(text)
    if fence:
        inner = fence.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            text = inner

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Slice from first { to last }
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    candidate = text[start:end + 1]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Repair trailing commas and retry
    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    # Final fallback: salvage complete objects from truncated / unterminated output.
    # Dense tables make the model emit a long entity list that can be cut off
    # mid-array (no closing ]/}); the strict parses above then discard the whole
    # chunk. Here we recover every individually-complete {...} object so a
    # truncated response still yields the entities/relations it did produce.
    salvaged = _salvage_objects(text)
    if salvaged:
        return salvaged
    return None


def _scan_balanced_objects(text: str) -> List[str]:
    """Return every brace-balanced ``{...}`` substring, ignoring braces in strings.

    Truncated outer containers (e.g. an unclosed ``{"entities": [`` ) are skipped
    naturally because their opening brace never balances, while the complete inner
    objects before the cut-off are still returned.
    """
    spans: List[str] = []
    stack: List[int] = []
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            spans.append(text[start:i + 1])
    return spans


def _salvage_objects(text: str) -> Optional[Dict[str, Any]]:
    """Recover {entities|relations} from a truncated/garbled JSON response."""
    entities: List[Any] = []
    relations: List[Any] = []
    for frag in _scan_balanced_objects(text):
        try:
            obj = json.loads(frag)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if "name" in obj:
            entities.append(obj)
        elif "subject" in obj and "object" in obj:
            relations.append(obj)
    out: Dict[str, Any] = {}
    if entities:
        out["entities"] = entities
    if relations:
        out["relations"] = relations
    return out or None


# ── Extractor ─────────────────────────────────────────────────────────────────

class EntityRelationExtractorV2:
    """Two-pass English extractor for financial knowledge graphs.

    Pass 1 — entity extraction:
        Input : chunk text
        Output: list of {name, type} dicts with exact text names

    Pass 2 — relation extraction:
        Input : chunk text + entity name list from pass 1
        Output: list of {subject, predicate, object} dicts where
                subject and object are exact names from pass 1

    Fallback — co-occurrence:
        When pass 2 returns 0 valid relations, every pair of entities
        that appear in the same chunk gets a CO_OCCURS edge.
        This guarantees graph connectivity even on extraction failures.
    """

    def __init__(
        self,
        llm: LLMClient,
        max_entities: int = 15,
        max_relations: int = 12,
        max_retries: int = 2,
        cooccurrence_fallback: bool = True,
        max_output_tokens: int = 4096,
    ) -> None:
        self.llm = llm
        self.max_entities = max_entities
        self.max_relations = max_relations
        self.max_retries = max_retries
        self.cooccurrence_fallback = cooccurrence_fallback
        # Dense tables yield long entity lists; give the model enough room to
        # finish the JSON instead of truncating mid-array (the global llm default
        # of 1024 is too small here). Salvage in _parse_json is the safety net.
        self.max_output_tokens = max_output_tokens

    # ── Public API ─────────────────────────────────────────────────────────
    def extract(self, chunk: Chunk) -> Dict[str, Any]:
        """Full extraction for one chunk. Returns extraction dict ready for GraphBuilderV2.

        Returns:
            {
                "entities": [{"name": str, "type": str}, ...],
                "relations": [{"subject": str, "predicate": str, "object": str}, ...],
                "cooccurrence": bool   # True if relations are co-occurrence fallback
            }
        """
        # Pass 1: entities
        entities = self._extract_entities(chunk)

        if not entities:
            return {"entities": [], "relations": [], "cooccurrence": False}

        # Pass 2: relations
        relations = self._extract_relations(chunk, entities)

        # Fallback: co-occurrence edges
        cooccurrence = False
        if not relations and self.cooccurrence_fallback and len(entities) >= 2:
            relations = self._cooccurrence_relations(entities)
            cooccurrence = True
            logger.debug(
                f"[extractor_v2] {chunk.chunk_id}: "
                f"relation extraction empty → {len(relations)} co-occurrence edges"
            )

        return {
            "entities": entities,
            "relations": relations,
            "cooccurrence": cooccurrence,
        }

    def extract_batch_windowed(
        self,
        chunks: List[Chunk],
        window_size: int = 3,
        stride: int = 1,
        progress_interval: int = 10,
    ) -> List[Dict[str, Any]]:
        """Sliding window extraction over consecutive same-page chunks.

        Returns one result dict per original chunk (same length as input).
        """
        results: List[Dict[str, Any]] = [
            {"entities": [], "relations": [], "cooccurrence": False}
            for _ in chunks
        ]
        entity_seen: List[set] = [set() for _ in chunks]
        relation_seen: List[set] = [set() for _ in chunks]

        windows: List[List[int]] = []
        i = 0
        while i < len(chunks):
            page_end = i
            while page_end < len(chunks) and chunks[page_end].page_num == chunks[i].page_num:
                page_end += 1
            j = i
            while j < page_end:
                win_end = min(j + window_size, page_end)
                windows.append(list(range(j, win_end)))
                j += stride
                if j >= page_end:
                    break
            i = page_end

        logger.info(
            f"[extractor_v2] windowed: {len(windows)} windows from "
            f"{len(chunks)} chunks (window={window_size}, stride={stride})"
        )

        n_entity_ok, n_rel_ok, n_cooc = 0, 0, 0
        for wi, win_indices in enumerate(windows, 1):
            if wi % progress_interval == 0:
                logger.info(
                    f"[extractor_v2] window {wi}/{len(windows)} — "
                    f"entity_ok={n_entity_ok}, rel_ok={n_rel_ok}, cooc={n_cooc}"
                )
            combined_text = "\n".join(chunks[idx].text for idx in win_indices)
            window_chunk = Chunk(
                chunk_id=chunks[win_indices[0]].chunk_id,
                text=combined_text,
                page_num=chunks[win_indices[0]].page_num,
                char_start=chunks[win_indices[0]].char_start,
                char_end=chunks[win_indices[-1]].char_end,
            )
            extraction = self.extract(window_chunk)

            if extraction["entities"]:
                n_entity_ok += 1
            if extraction["relations"] and not extraction["cooccurrence"]:
                n_rel_ok += 1
            if extraction["cooccurrence"]:
                n_cooc += 1

            for idx in win_indices:
                for ent in extraction["entities"]:
                    key = ent["name"].lower()
                    if key not in entity_seen[idx]:
                        entity_seen[idx].add(key)
                        results[idx]["entities"].append(ent)
                for rel in extraction["relations"]:
                    key = (rel["subject"].lower(), rel["predicate"], rel["object"].lower())
                    if key not in relation_seen[idx]:
                        relation_seen[idx].add(key)
                        results[idx]["relations"].append(rel)
                if extraction["cooccurrence"]:
                    results[idx]["cooccurrence"] = True

        n_chunks_with_entities = sum(1 for r in results if r["entities"])
        logger.info(
            f"[extractor_v2] Windowed done: {len(windows)} windows, "
            f"{len(chunks)} chunks | "
            f"chunks with entities: {n_chunks_with_entities}/{len(chunks)} | "
            f"windows entity_ok={n_entity_ok}, rel_ok={n_rel_ok}, cooc={n_cooc}"
        )
        return results

    def extract_batch(
        self, chunks: List[Chunk], progress_interval: int = 10
    ) -> List[Dict[str, Any]]:
        """Extract from all chunks sequentially."""
        results = []
        n_entity_ok, n_rel_ok, n_cooc = 0, 0, 0
        for i, chunk in enumerate(chunks, 1):
            if i % progress_interval == 0:
                logger.info(
                    f"[extractor_v2] {i}/{len(chunks)} chunks — "
                    f"entity_ok={n_entity_ok}, rel_ok={n_rel_ok}, cooc={n_cooc}"
                )
            r = self.extract(chunk)
            if r["entities"]:
                n_entity_ok += 1
            if r["relations"] and not r["cooccurrence"]:
                n_rel_ok += 1
            if r["cooccurrence"]:
                n_cooc += 1
            results.append(r)

        logger.info(
            f"[extractor_v2] Done: {len(chunks)} chunks | "
            f"entities extracted: {n_entity_ok} | "
            f"LLM relations: {n_rel_ok} | "
            f"co-occurrence fallback: {n_cooc}"
        )
        return results

    # ── Internal: entity extraction ────────────────────────────────────────
    def _extract_entities(self, chunk: Chunk) -> List[Dict[str, str]]:
        prompt = ENTITY_PROMPT.format(
            chunk_text=chunk.text[:2000],
            max_entities=self.max_entities,
        )
        messages = [
            {"role": "system", "content":
             "You are a financial knowledge graph extraction engine. "
             "Output only valid JSON. No explanation."},
            {"role": "user", "content": prompt},
        ]

        for attempt in range(self.max_retries):
            try:
                raw = self.llm.complete(messages, max_tokens=self.max_output_tokens)
                parsed = _parse_json(raw)
                if parsed and "entities" in parsed:
                    entities = self._clean_entities(parsed["entities"])
                    if entities:
                        return entities
            except Exception as e:
                logger.warning(f"[extractor_v2] Entity extraction error (attempt {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        return []

    def _clean_entities(self, raw_entities: List[Any]) -> List[Dict[str, str]]:
        """Filter out placeholder names and normalize."""
        result = []
        seen = set()
        for e in raw_entities:
            if not isinstance(e, dict):
                continue
            name = str(e.get("name", "")).strip()
            etype = str(e.get("type", "UNKNOWN")).strip().upper()
            # Skip placeholders and empty names
            if not name or len(name) < 2:
                continue
            if name.lower().startswith(("varlik", "varlık", "entity_", "ent_")):
                continue
            norm = name.lower()
            if norm in seen:
                continue
            seen.add(norm)
            result.append({"name": name, "type": etype})
        return result

    # ── Internal: relation extraction ──────────────────────────────────────
    def _extract_relations(
        self, chunk: Chunk, entities: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        if len(entities) < 2:
            return []

        entity_list = ", ".join(f'"{e["name"]}"' for e in entities)
        prompt = RELATION_PROMPT.format(
            chunk_text=chunk.text[:2000],
            entity_list=entity_list,
            max_relations=self.max_relations,
        )
        messages = [
            {"role": "system", "content":
             "You are a financial knowledge graph extraction engine. "
             "Output only valid JSON. No explanation."},
            {"role": "user", "content": prompt},
        ]

        entity_names_lower = {e["name"].lower() for e in entities}

        for attempt in range(self.max_retries):
            try:
                raw = self.llm.complete(messages, max_tokens=self.max_output_tokens)
                parsed = _parse_json(raw)
                if parsed and "relations" in parsed:
                    valid = self._validate_relations(
                        parsed["relations"], entity_names_lower
                    )
                    if valid:
                        return valid
            except Exception as e:
                logger.warning(f"[extractor_v2] Relation extraction error (attempt {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        return []

    def _validate_relations(
        self, raw_rels: List[Any], entity_names_lower: set
    ) -> List[Dict[str, str]]:
        """Keep only relations where subject and object are known entities."""
        valid = []
        for r in raw_rels:
            if not isinstance(r, dict):
                continue
            subj = str(r.get("subject", "")).strip()
            pred = str(r.get("predicate", "")).strip().upper()
            obj  = str(r.get("object",  "")).strip()
            if not subj or not pred or not obj:
                continue
            if subj.lower() not in entity_names_lower:
                continue
            if obj.lower() not in entity_names_lower:
                continue
            # Drop degenerate self-loops (e.g. the "TL→TL→TL" junk a model emits
            # when asked for relations over a bare table). Letting these through
            # would block the more useful co-occurrence fallback.
            if subj.lower() == obj.lower():
                continue
            valid.append({"subject": subj, "predicate": pred, "object": obj})
        return valid

    # ── Internal: co-occurrence fallback ───────────────────────────────────
    @staticmethod
    def _cooccurrence_relations(entities: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """All pairs of entities in the same chunk get a CO_OCCURS edge."""
        rels = []
        names = [e["name"] for e in entities]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                rels.append({
                    "subject": names[i],
                    "predicate": "CO_OCCURS",
                    "object": names[j],
                })
        return rels
