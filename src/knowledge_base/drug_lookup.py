"""Drug name lookup structures.

Builds an in-memory index over both brand names (medicine.csv) and generic
names (generic.csv), so a prescription drug token can be validated whether
it was written as a brand name ("Napa") or a generic name ("Paracetamol").

Matching levels, in order of strictness:
1. Exact match         — token matches a known name byte-for-byte.
2. Case-insensitive     — matches ignoring case only.
3. Normalized match     — matches after lowercasing, trimming, and
                          collapsing internal whitespace/punctuation
                          (e.g. "Napa." or "napa  " -> "napa").
Fuzzy matching (similarity-based, not exact) lives in fuzzy_matcher.py and
is applied only when the above three fail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[.,;:!?()\[\]{}'\"-]")


def normalize_name(name: str) -> str:
    """Normalize a drug/generic name for matching.

    Lowercases, strips punctuation, and collapses whitespace. This is a
    matching key only — original display names are preserved separately.
    """
    s = name.strip().lower()
    s = _PUNCT_RE.sub("", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


@dataclass
class DrugEntry:
    """A single indexed drug name, from either the brand or generic table."""

    display_name: str
    source: str  # "brand" | "generic"
    record: Dict[str, Any] = field(default_factory=dict)


class DrugLookup:
    """Builds and queries exact / case-insensitive / normalized indexes
    over brand names (medicine.csv) and generic names (generic.csv).
    """

    def __init__(
        self,
        medicine_df: Optional[pd.DataFrame] = None,
        generic_df: Optional[pd.DataFrame] = None,
        brand_name_column: str = "brand_name",
        generic_name_column: str = "generic_name",
    ):
        self._entries: List[DrugEntry] = []
        # exact_index: exact display string -> list[DrugEntry]
        self._exact_index: Dict[str, List[DrugEntry]] = {}
        # case_insensitive_index: lowercased display string -> list[DrugEntry]
        self._ci_index: Dict[str, List[DrugEntry]] = {}
        # normalized_index: fully normalized string -> list[DrugEntry]
        self._normalized_index: Dict[str, List[DrugEntry]] = {}

        if medicine_df is not None and brand_name_column in medicine_df.columns:
            self._index_dataframe(medicine_df, brand_name_column, source="brand")
        if generic_df is not None and generic_name_column in generic_df.columns:
            self._index_dataframe(generic_df, generic_name_column, source="generic")

        logger.info(
            "DrugLookup built: %d entries (%d unique exact, %d unique normalized)",
            len(self._entries),
            len(self._exact_index),
            len(self._normalized_index),
        )

    def _index_dataframe(self, df: pd.DataFrame, name_column: str, source: str) -> None:
        for _, row in df.iterrows():
            name = row.get(name_column)
            if not isinstance(name, str) or not name.strip():
                continue
            entry = DrugEntry(display_name=name, source=source, record=row.to_dict())
            self._entries.append(entry)
            self._exact_index.setdefault(name, []).append(entry)
            self._ci_index.setdefault(name.lower(), []).append(entry)
            self._normalized_index.setdefault(normalize_name(name), []).append(entry)

    @property
    def all_display_names(self) -> List[str]:
        """All indexed display names, for use as fuzzy-matching candidates."""
        return [e.display_name for e in self._entries]

    @property
    def size(self) -> int:
        return len(self._entries)

    def exact_match(self, query: str) -> List[DrugEntry]:
        return self._exact_index.get(query, [])

    def case_insensitive_match(self, query: str) -> List[DrugEntry]:
        return self._ci_index.get(query.lower(), [])

    def normalized_match(self, query: str) -> List[DrugEntry]:
        return self._normalized_index.get(normalize_name(query), [])

    def lookup(self, query: str) -> tuple[str, List[DrugEntry]]:
        """Try exact, then case-insensitive, then normalized matching.

        Returns (match_level, entries). match_level is one of
        "exact" | "case_insensitive" | "normalized" | "none".
        """
        if not query or not query.strip():
            return "none", []

        exact = self.exact_match(query)
        if exact:
            return "exact", exact

        ci = self.case_insensitive_match(query)
        if ci:
            return "case_insensitive", ci

        normalized = self.normalized_match(query)
        if normalized:
            return "normalized", normalized

        return "none", []
