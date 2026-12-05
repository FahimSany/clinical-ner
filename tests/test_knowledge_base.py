"""Unit tests for src/knowledge_base/*.

Exercises the knowledge base against the real synthetic medicine.csv /
generic.csv / dosage_form.csv committed in data/raw/.
"""

import pytest

from src.knowledge_base.drug_lookup import DrugLookup, normalize_name
from src.knowledge_base.fuzzy_matcher import FuzzyMatcher
from src.knowledge_base.validator import DrugKnowledgeBase


@pytest.fixture(scope="module")
def kb() -> DrugKnowledgeBase:
    return DrugKnowledgeBase.from_config()


# --- normalize_name ---------------------------------------------------

def test_normalize_name_lowercases_and_strips_punctuation():
    assert normalize_name("Napa.") == "napa"
    assert normalize_name("  Napa   Extra ") == "napa extra"
    assert normalize_name("A-Cold") == "acold"


# --- DrugLookup ---------------------------------------------------------

def test_lookup_built_from_real_synthetic_data(kb):
    # medicine.csv has 10 brand rows, generic.csv has 9 generic rows.
    assert kb.drug_lookup.size == 19


def test_exact_match_brand_name(kb):
    level, entries = kb.drug_lookup.lookup("Napa")
    assert level == "exact"
    assert entries[0].source == "brand"
    assert entries[0].display_name == "Napa"


def test_exact_match_generic_name(kb):
    level, entries = kb.drug_lookup.lookup("Paracetamol")
    assert level == "exact"
    assert entries[0].source == "generic"


def test_case_insensitive_match(kb):
    level, entries = kb.drug_lookup.lookup("napa")
    assert level == "case_insensitive"
    assert entries[0].display_name == "Napa"


def test_normalized_match_with_extra_whitespace(kb):
    level, entries = kb.drug_lookup.lookup("napa  extra")
    assert level == "normalized"
    assert entries[0].display_name == "Napa Extra"


def test_no_match_for_unknown_name(kb):
    level, entries = kb.drug_lookup.lookup("Zzznonexistentdrug")
    assert level == "none"
    assert entries == []


# --- FuzzyMatcher --------------------------------------------------------

def test_fuzzy_matcher_finds_typo():
    matcher = FuzzyMatcher(candidates=["Paracetamol", "Amoxicillin", "Metformin"], min_similarity=0.80)
    matches = matcher.find_matches("Paracitamol")  # typo: i instead of e
    assert len(matches) >= 1
    assert matches[0].candidate == "Paracetamol"
    assert 0.80 <= matches[0].similarity <= 1.0


def test_fuzzy_matcher_respects_min_similarity_threshold():
    matcher = FuzzyMatcher(candidates=["Paracetamol"], min_similarity=0.99)
    matches = matcher.find_matches("Completely different word")
    assert matches == []


def test_fuzzy_matcher_empty_query_returns_nothing():
    matcher = FuzzyMatcher(candidates=["Paracetamol"])
    assert matcher.find_matches("") == []


# --- DrugKnowledgeBase.validate_drug --------------------------------------

def test_validate_drug_exact_brand_match(kb):
    result = kb.validate_drug("Napa")
    assert result.validated is True
    assert result.matched_database_entry["brand_name"] == "Napa"
    assert result.possible_matches == []


def test_validate_drug_exact_generic_match(kb):
    result = kb.validate_drug("Amoxicillin")
    assert result.validated is True
    assert result.matched_database_entry["generic_name"] == "Amoxicillin"


def test_validate_drug_fuzzy_typo_is_not_auto_corrected(kb):
    result = kb.validate_drug("Paracitamol")  # typo
    assert result.validated is False
    assert result.matched_database_entry is None
    assert len(result.possible_matches) >= 1
    assert result.possible_matches[0]["drug"] == "Paracetamol"
    assert 0 < result.possible_matches[0]["similarity"] <= 1


def test_validate_drug_completely_unknown_has_no_possible_matches(kb):
    result = kb.validate_drug("Xyzabc123NotADrug")
    assert result.validated is False
    assert result.possible_matches == []


def test_validate_drug_to_dict_matches_spec_shape(kb):
    result = kb.validate_drug("Paracitamol")
    d = result.to_dict()
    assert d["predicted_drug"] == "Paracitamol"
    assert d["validated"] is False
    assert "possible_matches" in d
    assert "drug" in d["possible_matches"][0]
    assert "similarity" in d["possible_matches"][0]


# --- DrugKnowledgeBase.validate_dosage -------------------------------------

def test_validate_dosage_simple_mg(kb):
    result = kb.validate_dosage("500mg")
    assert result.validated is True
    assert result.parsed_amount == 500.0
    assert result.parsed_unit == "mg"


def test_validate_dosage_with_space(kb):
    result = kb.validate_dosage("500 mg")
    assert result.validated is True
    assert result.parsed_amount == 500.0


def test_validate_dosage_compound_unit(kb):
    result = kb.validate_dosage("4 mg/5 ml")
    assert result.validated is True
    assert result.parsed_amount == 4.0
    assert "mg/5" in result.parsed_unit or result.parsed_unit == "mg/5 ml"


def test_validate_dosage_with_form_word_matches_dosage_form(kb):
    result = kb.validate_dosage("500mg/vial")
    assert result.validated is True
    assert result.parsed_unit == "mg/vial"


def test_validate_dosage_no_unit_is_invalid(kb):
    result = kb.validate_dosage("twice daily")
    assert result.validated is False
    assert result.reason is not None


def test_validate_dosage_to_dict_shape(kb):
    d = kb.validate_dosage("500mg").to_dict()
    assert d["predicted_dosage"] == "500mg"
    assert d["validated"] is True
    assert d["parsed_amount"] == 500.0
    assert d["parsed_unit"] == "mg"
