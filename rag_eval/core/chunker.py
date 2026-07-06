"""5 different chunking strategies + ChunkerFactory.

Common architecture (template method): page text is first split into blocks
(_segment): markdown tables become atomic single chunks (never split mid-line),
prose blocks are split by each strategy's _chunk_prose() method. Noise lines
(<!-- image -->, AKBANK footer) are dropped; headings are attached as context to
the table / first prose chunk. This keeps table atomicity consistent across ALL
strategies (fixed, recursive, semantic, sentence).
"""
from __future__ import annotations

import itertools
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from rag_eval.core.schema import Chunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Base class (template method + shared table/prose segmentation)
# ---------------------------------------------------------------------------

class BaseChunker(ABC):
    """Base class for all chunkers."""

    strategy_name: str = "base"

    # Markdown structure detection
    _TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
    _HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
    _NOISE_RE = re.compile(r"^\s*(<!--.*-->|AKBANK)\s*$", re.IGNORECASE)

    # Process-wide monotonic counter — unique id even if char_start collides.
    _id_counter = itertools.count(1)

    @staticmethod
    def _make_id(page_num: int, start: int) -> str:
        return f"p{page_num:04d}_c{start:06d}_{next(BaseChunker._id_counter):05d}"

    # ----- template method: all chunkers share this -----
    def chunk(self, pages: List[Dict[str, Any]]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for page in pages:
            text: str = page["text"]
            page_num: int = page["page_num"]
            if not text.strip():
                continue

            char_pos = 0
            for kind, seg_text, heading in self._segment(text):
                if kind == "table":
                    ttext = f"{heading}\n{seg_text}".strip() if heading else seg_text
                    chunks.append(self._mk_chunk(page_num, char_pos, ttext, "table"))
                    char_pos += len(ttext) + 1
                    continue

                # prose: strategy-specific splitting
                first = True
                for piece in self._chunk_prose(seg_text):
                    piece = piece.strip()
                    if not piece:
                        continue
                    if first and heading:  # attach the heading only to the first piece
                        piece = f"{heading}\n{piece}"
                        first = False
                    chunks.append(self._mk_chunk(page_num, char_pos, piece, "prose"))
                    char_pos += len(piece) + 1

        logger.info(f"{type(self).__name__}: {len(chunks)} chunks created.")
        return chunks

    def _mk_chunk(self, page_num: int, char_pos: int, text: str, block: str) -> Chunk:
        return Chunk(
            chunk_id=self._make_id(page_num, char_pos),
            text=text,
            page_num=page_num,
            char_start=char_pos,
            char_end=char_pos + len(text),
            metadata={"strategy": self.strategy_name, "block": block},
        )

    @abstractmethod
    def _chunk_prose(self, text: str) -> List[str]:
        """Splits prose text into strategy-specific pieces (list of strings)."""

    # ----- shared helpers -----
    def _is_noise_line(self, line: str) -> bool:
        return bool(self._NOISE_RE.match(line))

    def _segment(self, text: str):
        """Splits a page into ordered (kind, text, heading) blocks.

        kind="table": >=2 consecutive markdown table lines (header+separator line).
        kind="prose": the rest of the content. Heading and noise lines are removed
                      from the prose body; the heading is carried into the block as context.
        """
        lines = text.split("\n")
        segments: List[tuple] = []
        prose_buf: List[str] = []
        last_heading = ""

        def flush_prose() -> None:
            if prose_buf:
                joined = "\n".join(prose_buf).strip()
                if joined:
                    segments.append(("prose", joined, last_heading))
                prose_buf.clear()

        i, n = 0, len(lines)
        while i < n:
            line = lines[i]
            if self._TABLE_LINE_RE.match(line):
                j = i
                table_lines: List[str] = []
                while j < n and self._TABLE_LINE_RE.match(lines[j]):
                    table_lines.append(lines[j])
                    j += 1
                if len(table_lines) >= 2:  # a real table
                    flush_prose()
                    segments.append(("table", "\n".join(table_lines).strip(), last_heading))
                    i = j
                    continue
                # a lone `|` line -> treat as plain text

            if self._HEADING_RE.match(line):
                # a heading closes the previous block (with its own heading) and starts a new one
                flush_prose()
                last_heading = line.strip()
                i += 1
                continue
            if self._is_noise_line(line):
                i += 1
                continue
            prose_buf.append(line)
            i += 1

        flush_prose()
        return segments

    def _split_sentences(self, text: str) -> List[str]:
        """Sentence splitting (spaCy if available, otherwise a regex fallback)."""
        try:
            import spacy
            if not hasattr(self, "_nlp"):
                try:
                    self._nlp = spacy.load("xx_sent_ud_sm")
                except OSError:
                    self._nlp = None
            if self._nlp:
                doc = self._nlp(text[:50000])
                return [s.text.strip() for s in doc.sents if s.text.strip()]
        except ImportError:
            pass
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# ---------------------------------------------------------------------------
# 1. Fixed-size chunker
# ---------------------------------------------------------------------------

class FixedSizeChunker(BaseChunker):
    """Fixed-size pieces by character count, with overlap support."""

    strategy_name = "fixed"

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _chunk_prose(self, text: str) -> List[str]:
        pieces: List[str] = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                pieces.append(piece)
            start += step
        return pieces


# ---------------------------------------------------------------------------
# 2. Recursive chunker
# ---------------------------------------------------------------------------

class RecursiveChunker(BaseChunker):
    """Recursive splitting by hierarchical separators."""

    strategy_name = "recursive"
    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: Optional[List[str]] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def _chunk_prose(self, text: str) -> List[str]:
        splits = self._split(text, self.separators)
        return self._merge_texts(splits)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if not separators:
            return [text]
        sep = separators[0]
        if sep == "":
            return list(text)
        parts = text.split(sep)
        result: List[str] = []
        for part in parts:
            if len(part) > self.chunk_size and len(separators) > 1:
                result.extend(self._split(part, separators[1:]))
            else:
                result.append(part)
        return [p for p in result if p.strip()]

    def _merge_texts(self, splits: List[str]) -> List[str]:
        pieces: List[str] = []
        current: List[str] = []
        current_len = 0
        for split in splits:
            if current_len + len(split) > self.chunk_size and current:
                merged = " ".join(current).strip()
                if merged:
                    pieces.append(merged)
                # overlap: carry the last two pieces
                current = current[-2:] if len(current) >= 2 else []
                current_len = sum(len(s) for s in current)
            current.append(split)
            current_len += len(split)
        if current:
            merged = " ".join(current).strip()
            if merged:
                pieces.append(merged)
        return pieces


# ---------------------------------------------------------------------------
# 3. Semantic chunker
# ---------------------------------------------------------------------------

class SemanticChunker(BaseChunker):
    """Semantic splitting based on sentence embeddings.

    A new piece starts when the cosine distance between neighboring sentences
    exceeds the threshold.
    """

    strategy_name = "semantic"

    def __init__(
        self,
        embedder: Any,          # BaseEmbedder (typed as Any to avoid a circular import)
        breakpoint_threshold: float = 0.8,
        min_chunk_size: int = 100,
    ) -> None:
        self.embedder = embedder
        self.breakpoint_threshold = breakpoint_threshold
        self.min_chunk_size = min_chunk_size

    def _chunk_prose(self, text: str) -> List[str]:
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [text.strip()] if text.strip() else []
        return self._group_sentence_texts(sentences)

    def _group_sentence_texts(self, sentences: List[str]) -> List[str]:
        embeddings = self.embedder.embed_documents(sentences)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normed = embeddings / (norms + 1e-8)
        similarities = (normed[:-1] * normed[1:]).sum(axis=1)  # (n-1,)

        groups: List[List[str]] = []
        current_group = [sentences[0]]
        for i, sim in enumerate(similarities):
            if sim < self.breakpoint_threshold:
                groups.append(current_group)
                current_group = []
            current_group.append(sentences[i + 1])
        groups.append(current_group)

        pieces: List[str] = []
        for group in groups:
            text = " ".join(group).strip()
            if not text:
                continue
            if len(text) < self.min_chunk_size and pieces:
                pieces[-1] = (pieces[-1] + " " + text).strip()  # merge the short piece into the previous one
                continue
            pieces.append(text)
        return pieces


# ---------------------------------------------------------------------------
# 4. Sentence chunker
# ---------------------------------------------------------------------------

class SentenceChunker(BaseChunker):
    """Groups N bullet/sentence units together, with M-unit overlap.

    Prose is split into units at bullet boundaries; each bullet is a unit,
    plain paragraphs are split into sentences. Tables are kept atomic (by the
    base class).
    """

    strategy_name = "sentence"
    # Bullet prefix: "- ", "* ", "&gt; ", "> "
    _BULLET_RE = re.compile(r"^\s*([-*]|&gt;+|>+)\s+")

    def __init__(self, sentences_per_chunk: int = 5, overlap: int = 1) -> None:
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap = overlap

    def _chunk_prose(self, text: str) -> List[str]:
        units = self._split_units(text)
        if not units:
            return []
        step = max(1, self.sentences_per_chunk - self.overlap)
        pieces: List[str] = []
        for i in range(0, len(units), step):
            group = units[i : i + self.sentences_per_chunk]
            piece = " ".join(group).strip()
            if piece:
                pieces.append(piece)
        return pieces

    def _split_units(self, text: str) -> List[str]:
        """Splits prose into units: noise/heading lines are dropped; each bullet
        line is a unit; plain paragraphs are split into sentences."""
        units: List[str] = []
        for raw in text.split("\n"):
            line = raw.strip()
            if not line or self._is_noise_line(line) or self._HEADING_RE.match(line):
                continue
            line = self._BULLET_RE.sub("", line)  # strip the bullet marker
            for part in re.split(r"(?<=[.!?])\s+", line):
                part = part.strip()
                if part:
                    units.append(part)
        return units


# ---------------------------------------------------------------------------
# 5. Page chunker
# ---------------------------------------------------------------------------

class PageChunker(BaseChunker):
    """Treats each PDF page as a single chunk (tables included)."""

    strategy_name = "page"

    def _chunk_prose(self, text: str) -> List[str]:  # not used because chunk() is overridden
        return [text.strip()] if text.strip() else []

    def chunk(self, pages: List[Dict[str, Any]]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for page in pages:
            text: str = page["text"]
            page_num: int = page["page_num"]
            if not text.strip():
                continue
            chunks.append(
                Chunk(
                    chunk_id=self._make_id(page_num, 0),
                    text=text.strip(),
                    page_num=page_num,
                    char_start=0,
                    char_end=len(text),
                    metadata={"strategy": "page", "block": "page"},
                )
            )
        logger.info(f"PageChunker: {len(chunks)} chunks created.")
        return chunks


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class ChunkerFactory:
    """Creates the right chunker based on the configuration."""

    @staticmethod
    def create(strategy: str, config: Dict[str, Any], embedder: Any = None) -> BaseChunker:
        """
        Args:
            strategy: "fixed" | "recursive" | "semantic" | "sentence" | "page"
            config: configuration dict for the chunking strategy
            embedder: required for SemanticChunker (None for the others)
        """
        if strategy == "fixed":
            return FixedSizeChunker(
                chunk_size=config.get("chunk_size", 512),
                chunk_overlap=config.get("chunk_overlap", 64),
            )
        if strategy == "recursive":
            return RecursiveChunker(
                chunk_size=config.get("chunk_size", 512),
                chunk_overlap=config.get("chunk_overlap", 64),
                separators=config.get("separators"),
            )
        if strategy == "semantic":
            if embedder is None:
                raise ValueError("embedder is required for SemanticChunker.")
            return SemanticChunker(
                embedder=embedder,
                breakpoint_threshold=config.get("breakpoint_threshold", 0.8),
                min_chunk_size=config.get("min_chunk_size", 100),
            )
        if strategy == "sentence":
            return SentenceChunker(
                sentences_per_chunk=config.get("sentences_per_chunk", 5),
                overlap=config.get("overlap_sentences", 1),
            )
        if strategy == "page":
            return PageChunker()

        raise ValueError(f"Unknown chunking strategy: {strategy!r}")
