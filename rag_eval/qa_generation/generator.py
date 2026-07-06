"""Automatically builds a QA dataset from a financial document."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag_eval.core.llm_client import LLMClient
from rag_eval.core.schema import QAPair
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


QA_GEN_PROMPT = """You are given a section from a financial document ({doc_title}).
Generate {n} question-answer pairs from this section.

Question type: {question_type}
- factoid: Single-answer factual or numerical questions (e.g. "What is the net profit?")
- comparison: Comparative questions (e.g. "How did ROE change compared to the prior period?")
- multi_hop: Questions requiring multiple pieces of information (e.g. "Which segment contributed most to loan growth?")

Rules:
- Questions and answers must be in English
- Answers must be based ONLY on information explicitly present in the section below
- Do NOT write questions without a clear answer in the section; do NOT write generic/meta questions ("what is this section about?")
- Answers should be concise and specific

Section (Page {page_num}):
{chunk_text}

Reply in ONLY this JSON format:
{{"qa_pairs": [{{"question": "...", "ground_truth": "...", "question_type": "{question_type}"}}]}}

/no_think"""


class QAGenerator:
    """Generates QA pairs from PDF pages using an LLM."""

    def __init__(self, llm: LLMClient, config: Dict[str, Any]) -> None:
        self.llm = llm
        self.config = config

    def generate_from_pages(
        self,
        pages: List[Dict[str, Any]],
        n_total: int = 50,
        output_path: Optional[str | Path] = None,
    ) -> List[QAPair]:
        """Generates QA pairs from PDF pages.

        Args:
            pages: output of PDFLoader.load_pages()
            n_total: Target number of questions (approximate)
            output_path: Path to save a JSONL file (optional)

        Returns:
            A list of QAPairs
        """
        question_types = self.config.get("question_types", ["factoid", "comparison", "multi_hop"])
        sampled_pages = self._sample_pages(pages)

        n_per_page = max(1, n_total // len(sampled_pages))
        all_qa_pairs: List[QAPair] = []

        for page in sampled_pages:
            if not page["text"].strip() or page["char_count"] < 50:
                continue

            # Try different question types for each page
            q_type = question_types[len(all_qa_pairs) % len(question_types)]
            n_this = min(n_per_page, 3)  # max 3 questions per page

            try:
                pairs = self._generate_for_page(page, q_type, n_this)
                all_qa_pairs.extend(pairs)
                logger.info(
                    f"  Page {page['page_num']}: {len(pairs)} questions generated "
                    f"(total: {len(all_qa_pairs)})"
                )
            except Exception as e:
                logger.warning(f"  Page {page['page_num']} skipped: {e}")

            if len(all_qa_pairs) >= n_total:
                break

        # Remove duplicates
        unique = self._deduplicate(all_qa_pairs)
        logger.info(f"QA generation complete: {len(unique)} unique pairs.")

        if output_path:
            self._save(unique, output_path)

        return unique

    def _generate_for_page(
        self, page: Dict[str, Any], question_type: str, n: int
    ) -> List[QAPair]:
        # Truncate very long pages
        text = page["text"][:3000]
        doc_title = self.config.get("doc_title", "financial document")
        prompt = QA_GEN_PROMPT.format(
            n=n,
            question_type=question_type,
            page_num=page["page_num"],
            chunk_text=text,
            doc_title=doc_title,
        )

        result = self.llm.complete_with_json(
            [{"role": "user", "content": prompt}]
        )

        pairs: List[QAPair] = []
        for item in result.get("qa_pairs", []):
            q = item.get("question", "").strip()
            a = item.get("ground_truth", "").strip()
            if q and a and len(q) > 10 and len(a) > 5:
                pairs.append(
                    QAPair(
                        question=q,
                        ground_truth=a,
                        source_pages=[page["page_num"]],
                        question_type=item.get("question_type", question_type),
                    )
                )
        return pairs

    def _sample_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Stratified sampling by splitting the document into three regions."""
        # Filter out empty pages
        valid = [p for p in pages if p["char_count"] > 50]
        if not valid:
            return pages

        n = len(valid)
        third = max(1, n // 3)

        first_third = valid[:third]
        mid_third = valid[third : 2 * third]
        last_third = valid[2 * third :]

        # Sample roughly equal numbers from each third
        k = max(1, min(10, third))

        def sample_section(section, k):
            if len(section) <= k:
                return section
            step = len(section) // k
            return [section[i] for i in range(0, len(section), step)][:k]

        sampled = (
            sample_section(first_third, k)
            + sample_section(mid_third, k)
            + sample_section(last_third, k)
        )
        random.shuffle(sampled)
        return sampled

    def _deduplicate(self, pairs: List[QAPair]) -> List[QAPair]:
        """Removes duplicate questions (case-insensitive)."""
        seen: set = set()
        unique: List[QAPair] = []
        for pair in pairs:
            key = pair.question.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(pair)
        return unique

    @staticmethod
    def _save(pairs: List[QAPair], path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for pair in pairs:
                row = {
                    "question": pair.question,
                    "ground_truth": pair.ground_truth,
                    "source_pages": pair.source_pages,
                    "question_type": pair.question_type,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info(f"QA dataset saved: {path} ({len(pairs)} pairs)")

    @staticmethod
    def load(path: str | Path) -> List[QAPair]:
        """Loads a QAPair list from a JSONL file."""
        pairs: List[QAPair] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                pairs.append(
                    QAPair(
                        question=row["question"],
                        ground_truth=row["ground_truth"],
                        source_pages=row.get("source_pages", []),
                        question_type=row.get("question_type", "factoid"),
                    )
                )
        return pairs
