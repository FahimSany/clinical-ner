"""Character-span annotations -> word-level BIO tags.

This module handles the first tagging pass: raw text + character-level
entity spans -> a whitespace/punctuation-aware word tokenization with a
BIO tag per word. Subword-level alignment (for the BioBERT tokenizer)
happens later, in src/data/dataset.py, using this module's output as input.

Design choices:
- Entities are sorted by start position; on overlap, the earlier-starting
  (then longer) entity wins and the conflicting one is dropped and logged.
  This is a deliberate, auditable policy — silently keeping both would
  produce contradictory labels for the same token.
- Label mapping (raw dataset label -> DRUG/DOSAGE) is applied here so
  downstream code only ever sees canonical tags.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Splits on whitespace while keeping common punctuation as separate tokens,
# and keeps digit+unit chunks like "500mg" together (they're one token here;
# the BioBERT WordPiece tokenizer will subword-split them later).
_TOKEN_PATTERN = re.compile(
    r"[A-Za-z\u0980-\u09FF]+[.\-][A-Za-z\u0980-\u09FF0-9]+"  # hyphenated / dotted words
    r"|[A-Za-z0-9\u0980-\u09FF]+"                              # words / numbers / Bangla runs
    r"|[^\sA-Za-z0-9\u0980-\u09FF]"                             # single punctuation char
)


@dataclass
class Token:
    text: str
    start: int
    end: int


@dataclass
class BIORecord:
    """One text record converted to word-level tokens + BIO tags."""

    text: str
    tokens: List[str]
    tags: List[str]
    token_spans: List[Tuple[int, int]]
    dropped_entities: List[Dict[str, Any]] = field(default_factory=list)


def tokenize_with_spans(text: str) -> List[Token]:
    """Word-level tokenizer that preserves character offsets for each token.

    Kept intentionally simple (regex-based) because its only job is to
    produce a token stream whose spans we can compare against entity spans.
    Subword tokenization (BioBERT WordPiece) happens in a separate stage.
    """
    tokens: List[Token] = []
    for match in _TOKEN_PATTERN.finditer(text):
        tokens.append(Token(text=match.group(), start=match.start(), end=match.end()))
    return tokens


def _resolve_overlaps(
    entities: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Resolve overlapping entity spans deterministically.

    Sort by (start, -length) and greedily keep non-overlapping entities.
    Returns (kept, dropped).
    """
    sorted_entities = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    last_end = -1

    for ent in sorted_entities:
        if ent["start"] >= last_end:
            kept.append(ent)
            last_end = ent["end"]
        else:
            dropped.append(ent)

    # Restore original relative order isn't necessary; BIO assignment below
    # only needs kept spans sorted by start, which they already are.
    return kept, dropped


def convert_record_to_bio(
    text: str,
    entities: List[Dict[str, Any]],
    label_mapping: Dict[str, str],
    start_field: str = "start",
    end_field: str = "end",
    label_field: str = "label",
) -> BIORecord:
    """Convert one (text, character-span entities) pair into word-level BIO tags.

    Args:
        text: The original text (preserved unmodified in the output).
        entities: List of {"start": int, "end": int, "label": str} dicts,
            using whatever field names are configured (start_field etc.).
        label_mapping: Maps raw dataset labels (e.g. "MEDICINE") to
            canonical tag stems (e.g. "DRUG"). Entities whose label is not
            in this mapping are dropped (and logged) rather than guessed at.

    Returns:
        BIORecord with parallel `tokens` / `tags` lists and the character
        span of each token, plus a record of any dropped entities.
    """
    normalized_entities = []
    unmapped: List[Dict[str, Any]] = []
    for ent in entities:
        raw_label = ent.get(label_field)
        mapped = label_mapping.get(raw_label)
        if mapped is None:
            unmapped.append(ent)
            continue
        normalized_entities.append(
            {"start": ent[start_field], "end": ent[end_field], "label": mapped, "_raw_label": raw_label}
        )

    if unmapped:
        logger.warning("Dropped %d entities with unmapped labels: %s", len(unmapped), unmapped)

    kept_entities, overlap_dropped = _resolve_overlaps(normalized_entities)
    if overlap_dropped:
        logger.warning("Dropped %d entities due to span overlap: %s", len(overlap_dropped), overlap_dropped)

    tokens = tokenize_with_spans(text)
    tags = ["O"] * len(tokens)

    for ent in kept_entities:
        ent_start, ent_end, label = ent["start"], ent["end"], ent["label"]
        first_token_in_entity = True
        for i, tok in enumerate(tokens):
            # A token belongs to the entity if it overlaps the entity span at all.
            if tok.end <= ent_start:
                continue
            if tok.start >= ent_end:
                break
            tags[i] = f"B-{label}" if first_token_in_entity else f"I-{label}"
            first_token_in_entity = False

    return BIORecord(
        text=text,
        tokens=[t.text for t in tokens],
        tags=tags,
        token_spans=[(t.start, t.end) for t in tokens],
        dropped_entities=unmapped + overlap_dropped,
    )


def convert_dataset_to_bio(
    records: List[Dict[str, Any]],
    label_mapping: Dict[str, str],
    text_field: str = "text",
    entities_field: str = "entities",
    start_field: str = "start",
    end_field: str = "end",
    label_field: str = "label",
) -> List[BIORecord]:
    """Convert a full list of validated records to BIO format."""
    results: List[BIORecord] = []
    total_dropped = 0

    for record in records:
        bio = convert_record_to_bio(
            text=record[text_field],
            entities=record.get(entities_field, []),
            label_mapping=label_mapping,
            start_field=start_field,
            end_field=end_field,
            label_field=label_field,
        )
        results.append(bio)
        total_dropped += len(bio.dropped_entities)

    logger.info(
        "BIO conversion complete: %d records, %d entities dropped total (unmapped label or overlap).",
        len(results),
        total_dropped,
    )
    return results
