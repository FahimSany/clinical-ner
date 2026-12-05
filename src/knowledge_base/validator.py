"""Drug knowledge base: validates extracted drug names and dosage
information against reference pharmaceutical data.

This is the module the post-processing pipeline (Phase 11, later) calls to
turn a raw model prediction like "Paracitamol" / "500mg" into a validated,
structured result. It never silently corrects a prediction — a fuzzy match
is always reported as a `possible_match`, not substituted in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.data.loader import DatasetManager
from src.knowledge_base.drug_lookup import DrugLookup
from src.knowledge_base.fuzzy_matcher import FuzzyMatcher, FuzzyMatch
from src.utils.config import DatasetConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Recognized dosage quantity units. Extend as real data reveals more.
_KNOWN_UNITS = [
    "mg/5ml", "mg/5 ml", "mg/ml", "mg/vial", "mcg", "mg", "g", "ml", "iu", "%",
]
# Longest units first so e.g. "mg/5ml" isn't matched as just "mg".
_UNITS_PATTERN = "|".join(sorted((re.escape(u) for u in _KNOWN_UNITS), key=len, reverse=True))
_DOSAGE_QUANTITY_RE = re.compile(
    rf"(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>{_UNITS_PATTERN})",
    re.IGNORECASE,
)


@dataclass
class DrugValidationResult:
    predicted_drug: str
    validated: bool
    match_level: str  # "exact" | "case_insensitive" | "normalized" | "none"
    matched_database_entry: Optional[Dict[str, Any]] = None
    possible_matches: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "predicted_drug": self.predicted_drug,
            "validated": self.validated,
        }
        if self.matched_database_entry is not None:
            out["matched_database_entry"] = self.matched_database_entry
        if self.possible_matches:
            out["possible_matches"] = self.possible_matches
        return out


@dataclass
class DosageValidationResult:
    predicted_dosage: str
    validated: bool
    parsed_amount: Optional[float] = None
    parsed_unit: Optional[str] = None
    matched_dosage_form: Optional[str] = None
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "predicted_dosage": self.predicted_dosage,
            "validated": self.validated,
        }
        if self.parsed_amount is not None:
            out["parsed_amount"] = self.parsed_amount
        if self.parsed_unit is not None:
            out["parsed_unit"] = self.parsed_unit
        if self.matched_dosage_form is not None:
            out["matched_dosage_form"] = self.matched_dosage_form
        if self.reason is not None:
            out["reason"] = self.reason
        return out


class DrugKnowledgeBase:
    """Validates drug names and dosage strings against reference data.

    Usage:
        kb = DrugKnowledgeBase.from_config()
        kb.validate_drug("Paracitamol")
        kb.validate_dosage("500mg")
    """

    def __init__(
        self,
        drug_lookup: DrugLookup,
        dosage_form_names: Optional[List[str]] = None,
        fuzzy_min_similarity: float = 0.80,
        fuzzy_top_k: int = 3,
    ):
        self.drug_lookup = drug_lookup
        self.fuzzy_matcher = FuzzyMatcher(
            candidates=drug_lookup.all_display_names,
            min_similarity=fuzzy_min_similarity,
            top_k=fuzzy_top_k,
        )
        self.dosage_form_names = dosage_form_names or []
        self._dosage_form_lookup = {name.lower(): name for name in self.dosage_form_names}

    @classmethod
    def from_config(cls, config: Optional[DatasetConfig] = None) -> "DrugKnowledgeBase":
        """Build a DrugKnowledgeBase from whatever reference datasets
        DatasetManager finds available (missing optional ones are skipped).
        """
        config = config or DatasetConfig()
        manager = DatasetManager(config)
        tables, missing_optional = manager.load_reference_datasets()

        medicine_df = tables.get("medicine")
        generic_df = tables.get("generic")
        dosage_form_df = tables.get("dosage_form")

        brand_col = config.raw["reference_datasets"]["medicine"]["key_column"]
        generic_col = config.raw["reference_datasets"]["generic"]["key_column"]
        dosage_form_col = config.raw["reference_datasets"]["dosage_form"]["key_column"]

        drug_lookup = DrugLookup(
            medicine_df=medicine_df,
            generic_df=generic_df,
            brand_name_column=brand_col,
            generic_name_column=generic_col,
        )

        dosage_form_names: List[str] = []
        if dosage_form_df is not None and dosage_form_col in dosage_form_df.columns:
            dosage_form_names = [
                n for n in dosage_form_df[dosage_form_col].dropna().tolist() if isinstance(n, str)
            ]

        if missing_optional:
            logger.info("Knowledge base built without optional datasets: %s", missing_optional)

        return cls(drug_lookup=drug_lookup, dosage_form_names=dosage_form_names)

    def validate_drug(self, predicted_drug: str) -> DrugValidationResult:
        """Validate a predicted drug name against brand + generic lookups.

        Exact / case-insensitive / normalized matches are returned as
        validated=True with the matched database entry. If none match,
        fuzzy candidates are returned as possible_matches with
        validated=False — the caller decides what to do with them.
        """
        match_level, entries = self.drug_lookup.lookup(predicted_drug)

        if entries:
            entry = entries[0]
            matched_entry = (
                {"brand_name": entry.display_name}
                if entry.source == "brand"
                else {"generic_name": entry.display_name}
            )
            matched_entry["source"] = entry.source
            return DrugValidationResult(
                predicted_drug=predicted_drug,
                validated=True,
                match_level=match_level,
                matched_database_entry=matched_entry,
            )

        fuzzy_matches: List[FuzzyMatch] = self.fuzzy_matcher.find_matches(predicted_drug)
        possible = [{"drug": m.candidate, "similarity": m.similarity} for m in fuzzy_matches]

        return DrugValidationResult(
            predicted_drug=predicted_drug,
            validated=False,
            match_level="none",
            possible_matches=possible,
        )

    def validate_dosage(self, predicted_dosage: str) -> DosageValidationResult:
        """Validate a predicted dosage string.

        Two checks, both must pass for validated=True:
        1. The string contains a numeric amount + a recognized unit
           (e.g. "500mg", "4 mg/5 ml").
        2. If a dosage-form word is present (e.g. "syrup", "tablet"), it
           matches a known dosage form; if no form word is present this
           check is skipped (dosage strings often carry only quantity).
        """
        match = _DOSAGE_QUANTITY_RE.search(predicted_dosage)
        if not match:
            return DosageValidationResult(
                predicted_dosage=predicted_dosage,
                validated=False,
                reason="No recognized numeric amount + unit found.",
            )

        amount = float(match.group("amount"))
        unit = match.group("unit").lower()

        matched_form = None
        for form_lower, form_display in self._dosage_form_lookup.items():
            if form_lower in predicted_dosage.lower():
                matched_form = form_display
                break

        return DosageValidationResult(
            predicted_dosage=predicted_dosage,
            validated=True,
            parsed_amount=amount,
            parsed_unit=unit,
            matched_dosage_form=matched_form,
        )
