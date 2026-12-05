"""Unit tests for src/data/validator.py and the preprocessing pipeline."""

from src.data.validator import AnnotationValidator

VALID_LABELS = ["DRUG", "DOSAGE"]


def make_validator():
    return AnnotationValidator(valid_labels=VALID_LABELS)


def test_valid_record_passes():
    v = make_validator()
    record = {
        "text": "Take Napa 500mg",
        "entities": [
            {"start": 5, "end": 9, "label": "DRUG"},
            {"start": 10, "end": 15, "label": "DOSAGE"},
        ],
    }
    result = v.validate_record(record)
    assert result.is_valid
    assert result.errors == []


def test_missing_text_field_is_fatal():
    v = make_validator()
    result = v.validate_record({"entities": []})
    assert not result.is_valid
    assert any("Missing or empty 'text'" in e for e in result.errors)


def test_empty_text_is_fatal():
    v = make_validator()
    result = v.validate_record({"text": "", "entities": []})
    assert not result.is_valid


def test_entity_out_of_bounds_is_fatal():
    v = make_validator()
    record = {"text": "Napa", "entities": [{"start": 0, "end": 100, "label": "DRUG"}]}
    result = v.validate_record(record)
    assert not result.is_valid
    assert any("invalid boundary" in e for e in result.errors)


def test_entity_start_after_end_is_fatal():
    v = make_validator()
    record = {"text": "Napa 500mg", "entities": [{"start": 9, "end": 5, "label": "DRUG"}]}
    result = v.validate_record(record)
    assert not result.is_valid


def test_negative_start_is_fatal():
    v = make_validator()
    record = {"text": "Napa 500mg", "entities": [{"start": -1, "end": 4, "label": "DRUG"}]}
    result = v.validate_record(record)
    assert not result.is_valid


def test_missing_label_is_fatal():
    v = make_validator()
    record = {"text": "Napa 500mg", "entities": [{"start": 0, "end": 4}]}
    result = v.validate_record(record)
    assert not result.is_valid


def test_non_dict_entity_is_fatal():
    v = make_validator()
    record = {"text": "Napa 500mg", "entities": ["not-a-dict"]}
    result = v.validate_record(record)
    assert not result.is_valid


def test_unmapped_label_is_warning_not_fatal():
    v = make_validator()
    record = {"text": "Patient has fever", "entities": [{"start": 12, "end": 17, "label": "SYMPTOM"}]}
    result = v.validate_record(record)
    # Not in valid_labels, but this is a soft warning — record stays valid.
    assert result.is_valid
    assert any("unmapped label" in e for e in result.errors)


def test_overlap_is_warning_not_fatal():
    v = make_validator()
    record = {
        "text": "Napa Extra 665mg",
        "entities": [
            {"start": 0, "end": 10, "label": "DRUG"},
            {"start": 5, "end": 16, "label": "DOSAGE"},
        ],
    }
    result = v.validate_record(record)
    assert result.is_valid
    assert any("Overlapping" in e for e in result.errors)


def test_validate_dataset_drops_only_fatal_records():
    v = make_validator()
    records = [
        {"text": "Napa 500mg", "entities": [{"start": 0, "end": 4, "label": "DRUG"}]},
        {"entities": []},  # missing text -> fatal
        {"text": "", "entities": []},  # empty text -> fatal
    ]
    report = v.validate_dataset(records)
    assert report.total_records == 3
    assert report.num_valid == 1
    assert report.num_invalid == 2


def test_non_dict_record_is_fatal():
    v = make_validator()
    result = v.validate_record("not a dict")
    assert not result.is_valid
