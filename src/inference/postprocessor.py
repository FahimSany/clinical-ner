"""Post-processing: raw model output -> structured, validated entities.

Pipeline (per spec, Phase 11):
    Model Prediction
        -> Remove Special Tokens
        -> Merge Subword Tokens
        -> Merge BIO Entity Spans
        -> Normalize Text
        -> Validate Drug Names
        -> Validate Dosage Information
        -> Generate Structured JSON

This module is model-agnostic: it operates on already-computed per-subword
predicted label ids + confidence scores + offset mappings + word_ids, so it
works identically regardless of which model (BioBERT / mBERT / XLM-R)
produced them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.knowledge_base.validator import DrugKnowledgeBase
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class WordPrediction:
    """A single word's merged prediction (after collapsing its subwords)."""

    word_id: int
    tag: str
    confidence: float
    char_start: int
    char_end: int


@dataclass
class EntityPrediction:
    """A merged, contiguous entity span (one or more words)."""

    text: str
    entity_type: str  # "DRUG" | "DOSAGE"
    confidence: float
    char_start: int
    char_end: int


def merge_subwords_to_words(
    offset_mapping: Sequence[Tuple[int, int]],
    word_ids: Sequence[Optional[int]],
    predicted_ids: Sequence[int],
    probabilities: Sequence[Sequence[float]],
    id_to_label: Dict[int, str],
) -> List[WordPrediction]:
    """Collapse per-subword predictions into per-word predictions.

    Special tokens (word_id is None) are dropped. A word's tag is taken
    from its *first* subword (matching the training-time convention where
    only the first subword carries the word's true B-/I- tag — see
    src/data/dataset.py). A word's confidence is the mean softmax
    probability of the predicted class across all of its subwords, so a
    word where later subwords are less certain doesn't get inflated
    confidence from just its first piece.
    """
    words: List[WordPrediction] = []
    current_word_id: Optional[int] = None
    current_tag: Optional[str] = None
    current_confidences: List[float] = []
    current_start: Optional[int] = None
    current_end: Optional[int] = None

    def flush():
        if current_word_id is not None and current_tag is not None:
            words.append(
                WordPrediction(
                    word_id=current_word_id,
                    tag=current_tag,
                    confidence=sum(current_confidences) / len(current_confidences),
                    char_start=current_start,
                    char_end=current_end,
                )
            )

    for offset, word_id, pred_id, probs in zip(offset_mapping, word_ids, predicted_ids, probabilities):
        if word_id is None:
            continue  # special token ([CLS], [SEP], [PAD])

        confidence = float(probs[pred_id])
        tag = id_to_label[pred_id]
        start, end = offset

        if word_id != current_word_id:
            flush()
            current_word_id = word_id
            current_tag = tag  # first subword's tag wins
            current_confidences = [confidence]
            current_start = start
            current_end = end
        else:
            current_confidences.append(confidence)
            current_end = end  # extend to cover this subword too

    flush()
    return words


def merge_words_to_entities(words: List[WordPrediction], original_text: str) -> List[EntityPrediction]:
    """Group consecutive words with matching B-/I- tags of the same type
    into entity spans, extracting the actual substring from the original
    text via character offsets (not by re-joining tokens, which would lose
    original spacing/punctuation).
    """
    entities: List[EntityPrediction] = []
    current_type: Optional[str] = None
    current_start: Optional[int] = None
    current_end: Optional[int] = None
    current_confidences: List[float] = []

    def flush():
        if current_type is not None:
            text = original_text[current_start:current_end]
            entities.append(
                EntityPrediction(
                    text=text,
                    entity_type=current_type,
                    confidence=sum(current_confidences) / len(current_confidences),
                    char_start=current_start,
                    char_end=current_end,
                )
            )

    for word in words:
        if word.tag == "O":
            flush()
            current_type = None
            continue

        prefix, _, entity_type = word.tag.partition("-")

        if prefix == "B" or entity_type != current_type:
            # New entity starts here (either an explicit B-, or an I- with
            # no matching preceding B- of the same type — treat defensively
            # as a new span rather than silently merging mismatched types).
            flush()
            current_type = entity_type
            current_start = word.char_start
            current_end = word.char_end
            current_confidences = [word.confidence]
        else:
            # I- continuing the same entity type.
            current_end = word.char_end
            current_confidences.append(word.confidence)

    flush()
    return entities


def normalize_entity_text(text: str) -> str:
    """Light normalization for display/matching: trims whitespace.
    Deliberately does not lowercase or strip punctuation here — that's
    handled inside knowledge_base.drug_lookup.normalize_name() for
    matching, while the structured output should show the text as it
    actually appeared in the prescription.
    """
    return text.strip()


def build_structured_output(
    text: str,
    entities: List[EntityPrediction],
    knowledge_base: Optional[DrugKnowledgeBase] = None,
) -> Dict[str, Any]:
    """Build the final structured JSON result, matching the project spec's
    example output shape:

        {
            "input_text": "...",
            "entities": [
                {"text": ..., "type": "DRUG", "confidence": ..., "validated": ...,
                 "matched_database_entry": {...}},
                {"text": ..., "type": "DOSAGE", "confidence": ..., "validated": ...},
                ...
            ]
        }

    If `knowledge_base` is None, entities are returned without validation
    fields (validated defaults to False, no matched_database_entry).
    """
    result_entities = []

    for entity in entities:
        normalized_text = normalize_entity_text(entity.text)
        if not normalized_text:
            continue

        entry: Dict[str, Any] = {
            "text": normalized_text,
            "type": entity.entity_type,
            "confidence": round(entity.confidence, 4),
        }

        if knowledge_base is not None:
            if entity.entity_type == "DRUG":
                validation = knowledge_base.validate_drug(normalized_text)
                entry["validated"] = validation.validated
                if validation.matched_database_entry:
                    entry["matched_database_entry"] = validation.matched_database_entry
                if validation.possible_matches:
                    entry["possible_matches"] = validation.possible_matches
            elif entity.entity_type == "DOSAGE":
                dosage_validation = knowledge_base.validate_dosage(normalized_text)
                entry["validated"] = dosage_validation.validated
                if dosage_validation.parsed_amount is not None:
                    entry["parsed_amount"] = dosage_validation.parsed_amount
                    entry["parsed_unit"] = dosage_validation.parsed_unit
                if dosage_validation.matched_dosage_form:
                    entry["matched_dosage_form"] = dosage_validation.matched_dosage_form
        else:
            entry["validated"] = False

        result_entities.append(entry)

    return {"input_text": text, "entities": result_entities}
