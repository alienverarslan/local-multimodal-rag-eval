"""QA dataset quality filter."""
from __future__ import annotations

import re
from typing import List

from rag_eval.core.schema import QAPair
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class QAValidator:
    """Filters out low-quality or ungrounded QA pairs."""

    def __init__(
        self,
        min_question_len: int = 15,
        min_answer_len: int = 10,
        max_answer_len: int = 500,
    ) -> None:
        self.min_question_len = min_question_len
        self.min_answer_len = min_answer_len
        self.max_answer_len = max_answer_len

    def validate(self, pairs: List[QAPair]) -> List[QAPair]:
        """Filters out invalid pairs."""
        valid: List[QAPair] = []
        reasons: dict = {}

        for pair in pairs:
            reason = self._check(pair)
            if reason is None:
                valid.append(pair)
            else:
                reasons[reason] = reasons.get(reason, 0) + 1

        if reasons:
            logger.info(f"Filtered QA pairs: {dict(reasons)}")
        logger.info(f"Valid QA pairs: {len(valid)}/{len(pairs)}")
        return valid

    def _check(self, pair: QAPair) -> str | None:
        """Returns None if valid; a string with the reason if invalid."""
        q, a = pair.question.strip(), pair.ground_truth.strip()

        if len(q) < self.min_question_len:
            return "question_too_short"
        if len(a) < self.min_answer_len:
            return "answer_too_short"
        if len(a) > self.max_answer_len:
            return "answer_too_long"
        if not q.endswith("?"):
            # Some models write questions without a "?"; this is not a hard rule
            pass
        if self._is_generic(q):
            return "generic_question"
        if self._is_placeholder(a):
            return "placeholder_answer"
        return None

    @staticmethod
    def _is_generic(question: str) -> bool:
        """Detects overly generic questions."""
        generic_patterns = [
            r"^what( is| are)?$",
            r"^why\?",
            r"^how\?",
            r"explain",
        ]
        q_lower = question.lower()
        return any(re.search(p, q_lower) for p in generic_patterns)

    @staticmethod
    def _is_placeholder(answer: str) -> bool:
        """Detects placeholder answers produced by the LLM."""
        bad_starts = ["...", "i don't know", "not in context", "not provided"]
        a_lower = answer.lower()
        return any(a_lower.startswith(s) for s in bad_starts)
