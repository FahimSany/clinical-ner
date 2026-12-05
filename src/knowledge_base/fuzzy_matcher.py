"""Fuzzy (similarity-based) drug name matching.

Used only after exact / case-insensitive / normalized matching fail. Never
modifies the model's prediction — always returns candidate matches with a
similarity score for the caller (validator.py) to surface as
`possible_matches`, leaving the final judgment to a human or the calling
system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from rapidfuzz import fuzz, process

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FuzzyMatch:
    candidate: str
    similarity: float  # 0.0 - 1.0


class FuzzyMatcher:
    """Wraps rapidfuzz to find similar candidate strings for a query."""

    def __init__(self, candidates: List[str], min_similarity: float = 0.80, top_k: int = 3):
        """
        Args:
            candidates: Pool of known display names to match against
                (typically DrugLookup.all_display_names).
            min_similarity: Minimum similarity (0-1) for a candidate to be
                returned at all. Below this, we report "no match" rather
                than a low-confidence guess.
            top_k: Maximum number of candidates to return.
        """
        self.candidates = candidates
        self.min_similarity = min_similarity
        self.top_k = top_k

    def find_matches(self, query: str) -> List[FuzzyMatch]:
        """Return up to top_k candidates with similarity >= min_similarity,
        sorted by similarity descending. Never mutates `query`.
        """
        if not query or not query.strip() or not self.candidates:
            return []

        results = process.extract(
            query,
            self.candidates,
            scorer=fuzz.WRatio,
            limit=self.top_k,
        )
        # rapidfuzz returns (candidate, score_0_to_100, index)
        matches = [
            FuzzyMatch(candidate=cand, similarity=round(score / 100.0, 4))
            for cand, score, _ in results
            if (score / 100.0) >= self.min_similarity
        ]
        return matches
