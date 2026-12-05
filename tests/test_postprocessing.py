"""Unit tests for src/inference/postprocessor.py.

Uses hand-built (offset_mapping, word_ids, predicted_ids, probabilities)
tuples rather than a real model, so these tests are deterministic and
exercise the merging/normalization logic in isolation from model behavior.
"""

import pytest

from src.data.dataset import build_label_maps
from src.inference.postprocessor import (
    build_structured_output,
    merge_subwords_to_words,
    merge_words_to_entities,
    normalize_entity_text,
)
from src.knowledge_base.validator import DrugKnowledgeBase

LABELS = ["O", "B-DRUG", "I-DRUG", "B-DOSAGE", "I-DOSAGE"]
LABEL_TO_ID, ID_TO_LABEL = build_label_maps(LABELS)


def one_hot_probs(label: str, confidence: float = 0.95) -> list:
    """Build a probability vector where `label` gets `confidence` and the
    rest of the mass is spread over the other classes.
    """
    probs = [(1 - confidence) / (len(LABELS) - 1)] * len(LABELS)
    probs[LABEL_TO_ID[label]] = confidence
    return probs


# --- merge_subwords_to_words -----------------------------------------------

def test_merge_subwords_single_subword_per_word():
    # "Napa 500mg" -> [CLS] Napa 500mg [SEP], one subword each
    offset_mapping = [(0, 0), (0, 4), (5, 10), (0, 0)]
    word_ids = [None, 0, 1, None]
    predicted_ids = [LABEL_TO_ID["O"], LABEL_TO_ID["B-DRUG"], LABEL_TO_ID["B-DOSAGE"], LABEL_TO_ID["O"]]
    probs = [one_hot_probs("O"), one_hot_probs("B-DRUG", 0.9), one_hot_probs("B-DOSAGE", 0.8), one_hot_probs("O")]

    words = merge_subwords_to_words(offset_mapping, word_ids, predicted_ids, probs, ID_TO_LABEL)

    assert len(words) == 2
    assert words[0].tag == "B-DRUG" and words[0].char_start == 0 and words[0].char_end == 4
    assert abs(words[0].confidence - 0.9) < 1e-6
    assert words[1].tag == "B-DOSAGE" and words[1].char_start == 5 and words[1].char_end == 10


def test_merge_subwords_multi_subword_word_uses_first_subword_tag():
    # "Amoxicillin" split into 3 subwords, all predicted B-DRUG/I-DRUG/I-DRUG
    # (as the model would after training) -> word tag should be B-DRUG
    # (first subword's tag), and char span should cover the whole word.
    offset_mapping = [(0, 0), (0, 5), (5, 8), (8, 11), (0, 0)]
    word_ids = [None, 0, 0, 0, None]
    predicted_ids = [
        LABEL_TO_ID["O"], LABEL_TO_ID["B-DRUG"], LABEL_TO_ID["I-DRUG"], LABEL_TO_ID["I-DRUG"], LABEL_TO_ID["O"],
    ]
    probs = [
        one_hot_probs("O"), one_hot_probs("B-DRUG", 0.9), one_hot_probs("I-DRUG", 0.8),
        one_hot_probs("I-DRUG", 0.7), one_hot_probs("O"),
    ]

    words = merge_subwords_to_words(offset_mapping, word_ids, predicted_ids, probs, ID_TO_LABEL)

    assert len(words) == 1
    assert words[0].tag == "B-DRUG"  # first subword's tag wins
    assert words[0].char_start == 0
    assert words[0].char_end == 11  # spans the full word
    # confidence should be the mean across all 3 subwords: (0.9+0.8+0.7)/3
    assert abs(words[0].confidence - 0.8) < 1e-6


def test_merge_subwords_drops_special_tokens():
    offset_mapping = [(0, 0), (0, 4), (0, 0)]
    word_ids = [None, 0, None]
    predicted_ids = [LABEL_TO_ID["O"], LABEL_TO_ID["B-DRUG"], LABEL_TO_ID["O"]]
    probs = [one_hot_probs("O"), one_hot_probs("B-DRUG"), one_hot_probs("O")]
    words = merge_subwords_to_words(offset_mapping, word_ids, predicted_ids, probs, ID_TO_LABEL)
    assert len(words) == 1  # only the real word, no [CLS]/[SEP] entries


# --- merge_words_to_entities ------------------------------------------------

def test_merge_words_single_word_entity():
    from src.inference.postprocessor import WordPrediction

    words = [WordPrediction(word_id=0, tag="B-DRUG", confidence=0.9, char_start=0, char_end=4)]
    entities = merge_words_to_entities(words, "Napa 500mg")
    assert len(entities) == 1
    assert entities[0].text == "Napa"
    assert entities[0].entity_type == "DRUG"


def test_merge_words_multi_word_entity_spans_correctly():
    from src.inference.postprocessor import WordPrediction

    # "Bromhexine Hydrochloride" -> B-DRUG, I-DRUG
    words = [
        WordPrediction(word_id=0, tag="B-DRUG", confidence=0.9, char_start=0, char_end=10),
        WordPrediction(word_id=1, tag="I-DRUG", confidence=0.8, char_start=11, char_end=24),
    ]
    entities = merge_words_to_entities(words, "Bromhexine Hydrochloride syrup")
    assert len(entities) == 1
    assert entities[0].text == "Bromhexine Hydrochloride"
    assert entities[0].entity_type == "DRUG"
    assert abs(entities[0].confidence - 0.85) < 1e-6


def test_merge_words_separate_entities_not_merged():
    from src.inference.postprocessor import WordPrediction

    words = [
        WordPrediction(word_id=0, tag="B-DRUG", confidence=0.9, char_start=0, char_end=4),
        WordPrediction(word_id=1, tag="O", confidence=0.99, char_start=5, char_end=9),
        WordPrediction(word_id=2, tag="B-DOSAGE", confidence=0.85, char_start=10, char_end=15),
    ]
    entities = merge_words_to_entities(words, "Napa take 500mg")
    assert len(entities) == 2
    assert entities[0].entity_type == "DRUG"
    assert entities[1].entity_type == "DOSAGE"


def test_merge_words_dangling_I_tag_starts_new_span_defensively():
    # An I-DOSAGE with no preceding B-DOSAGE (shouldn't normally happen from
    # a well-trained model, but must not crash or silently merge with an
    # unrelated preceding entity).
    from src.inference.postprocessor import WordPrediction

    words = [WordPrediction(word_id=0, tag="I-DOSAGE", confidence=0.7, char_start=0, char_end=5)]
    entities = merge_words_to_entities(words, "500mg")
    assert len(entities) == 1
    assert entities[0].entity_type == "DOSAGE"


# --- normalize_entity_text --------------------------------------------------

def test_normalize_entity_text_trims_whitespace():
    assert normalize_entity_text("  Napa  ") == "Napa"


# --- build_structured_output ------------------------------------------------

@pytest.fixture(scope="module")
def kb() -> DrugKnowledgeBase:
    return DrugKnowledgeBase.from_config()


def test_structured_output_shape_matches_spec_example(kb):
    from src.inference.postprocessor import EntityPrediction

    entities = [
        EntityPrediction(text="Napa", entity_type="DRUG", confidence=0.96, char_start=5, char_end=9),
        EntityPrediction(text="500mg", entity_type="DOSAGE", confidence=0.94, char_start=10, char_end=15),
    ]
    result = build_structured_output("Take Napa 500mg twice daily", entities, kb)

    assert result["input_text"] == "Take Napa 500mg twice daily"
    assert len(result["entities"]) == 2

    drug_entry = result["entities"][0]
    assert drug_entry["text"] == "Napa"
    assert drug_entry["type"] == "DRUG"
    assert drug_entry["confidence"] == 0.96
    assert drug_entry["validated"] is True
    assert drug_entry["matched_database_entry"]["brand_name"] == "Napa"

    dosage_entry = result["entities"][1]
    assert dosage_entry["type"] == "DOSAGE"
    assert dosage_entry["validated"] is True
    assert dosage_entry["parsed_amount"] == 500.0


def test_structured_output_unvalidated_drug_gets_possible_matches(kb):
    from src.inference.postprocessor import EntityPrediction

    entities = [EntityPrediction(text="Paracitamol", entity_type="DRUG", confidence=0.7, char_start=0, char_end=11)]
    result = build_structured_output("Paracitamol 500mg", entities, kb)
    entry = result["entities"][0]
    assert entry["validated"] is False
    assert "matched_database_entry" not in entry
    assert "possible_matches" in entry
    assert entry["possible_matches"][0]["drug"] == "Paracetamol"


def test_structured_output_without_knowledge_base_still_works():
    from src.inference.postprocessor import EntityPrediction

    entities = [EntityPrediction(text="SomeDrug", entity_type="DRUG", confidence=0.5, char_start=0, char_end=8)]
    result = build_structured_output("SomeDrug 10mg", entities, knowledge_base=None)
    assert result["entities"][0]["validated"] is False
    assert "matched_database_entry" not in result["entities"][0]


def test_structured_output_empty_text_entity_is_skipped(kb):
    from src.inference.postprocessor import EntityPrediction

    entities = [EntityPrediction(text="   ", entity_type="DRUG", confidence=0.5, char_start=0, char_end=3)]
    result = build_structured_output("   ", entities, kb)
    assert result["entities"] == []
