"""Unit tests for src/data/bio_converter.py.

Covers: single-token drugs, multi-token drugs, dosage expressions,
punctuation-split dosages, Bangla text, Bangla-English mixed text,
overlapping entities, and unmapped labels.
"""

from src.data.bio_converter import (
    convert_record_to_bio,
    convert_dataset_to_bio,
    tokenize_with_spans,
)

LABEL_MAPPING = {"DRUG": "DRUG", "DOSAGE": "DOSAGE", "MEDICINE": "DRUG"}


def tag_pairs(record):
    return list(zip(record.tokens, record.tags))


def test_single_token_drug():
    text = "Take Napa 500mg twice daily"
    entities = [
        {"start": 5, "end": 9, "label": "DRUG"},
        {"start": 10, "end": 15, "label": "DOSAGE"},
    ]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    pairs = tag_pairs(record)
    assert ("Napa", "B-DRUG") in pairs
    assert ("500mg", "B-DOSAGE") in pairs
    assert pairs[0] == ("Take", "O")


def test_multi_token_drug():
    text = "Bromhexine Hydrochloride syrup"
    entities = [{"start": 0, "end": 25, "label": "DRUG"}]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    pairs = tag_pairs(record)
    assert pairs[0] == ("Bromhexine", "B-DRUG")
    assert pairs[1] == ("Hydrochloride", "I-DRUG")
    assert pairs[2] == ("syrup", "O")


def test_multi_token_dosage_with_unit_split():
    text = "Paracetamol 500 mg"
    entities = [
        {"start": 0, "end": 11, "label": "DRUG"},
        {"start": 12, "end": 19, "label": "DOSAGE"},
    ]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    pairs = tag_pairs(record)
    assert pairs == [
        ("Paracetamol", "B-DRUG"),
        ("500", "B-DOSAGE"),
        ("mg", "I-DOSAGE"),
    ]


def test_dosage_expression_with_punctuation():
    text = "Cloxacillin 500 mg/vial injection"
    entities = [
        {"start": 0, "end": 11, "label": "DRUG"},
        {"start": 12, "end": 23, "label": "DOSAGE"},
    ]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    pairs = tag_pairs(record)
    # "500 mg/vial" should split into 500 / mg / '/' / vial, all part of DOSAGE
    dosage_tokens = [t for t, tag in pairs if tag.endswith("DOSAGE")]
    assert dosage_tokens == ["500", "mg", "/", "vial"]
    assert pairs[0] == ("Cloxacillin", "B-DRUG")


def test_punctuation_is_separate_token_and_untagged():
    text = "Take Napa 500mg, twice daily."
    entities = [
        {"start": 5, "end": 9, "label": "DRUG"},
        {"start": 10, "end": 15, "label": "DOSAGE"},
    ]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    pairs = tag_pairs(record)
    assert (",", "O") in pairs
    assert (".", "O") in pairs


def test_bangla_text_only():
    text = "দিনে দুইবার খাবেন।"
    entities = []
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    assert all(tag == "O" for tag in record.tags)
    # Three Bangla word-runs, plus the trailing danda '।' as its own punctuation token.
    assert record.tokens == ["দিনে", "দুইবার", "খাবেন", "।"]


def test_bangla_english_code_mixed():
    text = "Napa 500mg দিনে দুইবার খাবেন।"
    entities = [
        {"start": 0, "end": 4, "label": "DRUG"},
        {"start": 5, "end": 10, "label": "DOSAGE"},
    ]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    pairs = tag_pairs(record)
    assert pairs[0] == ("Napa", "B-DRUG")
    assert pairs[1] == ("500mg", "B-DOSAGE")
    # Bangla tokens after the entities should all be O.
    assert all(tag == "O" for _, tag in pairs[2:])


def test_overlapping_entities_are_resolved_and_dropped_entity_reported():
    text = "Napa Extra 665mg"
    entities = [
        {"start": 0, "end": 10, "label": "DRUG"},   # "Napa Extra"
        {"start": 5, "end": 16, "label": "DOSAGE"},  # overlaps: "Extra 665mg"
    ]
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    # First entity (earlier start) wins; second is dropped.
    assert len(record.dropped_entities) == 1
    pairs = tag_pairs(record)
    assert pairs[0] == ("Napa", "B-DRUG")
    assert pairs[1] == ("Extra", "I-DRUG")


def test_unmapped_label_is_dropped_not_guessed():
    text = "Patient has fever and headache"
    entities = [{"start": 12, "end": 17, "label": "SYMPTOM"}]  # not in LABEL_MAPPING
    record = convert_record_to_bio(text, entities, LABEL_MAPPING)
    assert all(tag == "O" for tag in record.tags)
    assert len(record.dropped_entities) == 1
    assert record.dropped_entities[0]["label"] == "SYMPTOM"


def test_no_entities_all_outside():
    text = "Follow up in two weeks."
    record = convert_record_to_bio(text, [], LABEL_MAPPING)
    assert all(tag == "O" for tag in record.tags)


def test_dataset_level_conversion_counts_dropped_entities():
    records = [
        {
            "text": "Take Napa 500mg",
            "entities": [
                {"start": 5, "end": 9, "label": "DRUG"},
                {"start": 10, "end": 15, "label": "DOSAGE"},
            ],
        },
        {
            "text": "Patient has fever",
            "entities": [{"start": 12, "end": 17, "label": "SYMPTOM"}],
        },
    ]
    results = convert_dataset_to_bio(records, LABEL_MAPPING)
    assert len(results) == 2
    assert len(results[0].dropped_entities) == 0
    assert len(results[1].dropped_entities) == 1


def test_tokenizer_preserves_character_offsets():
    text = "Napa 500mg"
    tokens = tokenize_with_spans(text)
    for tok in tokens:
        assert text[tok.start : tok.end] == tok.text
