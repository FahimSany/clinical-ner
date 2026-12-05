"""Unit tests for src/evaluation/metrics.py and error_analysis.py."""

from src.data.dataset import IGNORE_INDEX, build_label_maps
from src.evaluation.error_analysis import analyze_errors, extract_entity_spans
from src.evaluation.metrics import compute_metrics, ids_to_label_sequences

LABELS = ["O", "B-DRUG", "I-DRUG", "B-DOSAGE", "I-DOSAGE"]
LABEL_TO_ID, ID_TO_LABEL = build_label_maps(LABELS)


def ids(*tags):
    return [LABEL_TO_ID[t] for t in tags]


# --- extract_entity_spans -------------------------------------------------

def test_extract_single_span():
    spans = extract_entity_spans(["O", "B-DRUG", "O"])
    assert len(spans) == 1
    assert spans[0].start_token == 1 and spans[0].end_token == 2 and spans[0].label == "DRUG"


def test_extract_multi_token_span():
    spans = extract_entity_spans(["B-DRUG", "I-DRUG", "I-DRUG", "O"])
    assert len(spans) == 1
    assert spans[0].start_token == 0 and spans[0].end_token == 3


def test_extract_multiple_spans():
    spans = extract_entity_spans(["B-DRUG", "O", "B-DOSAGE", "I-DOSAGE"])
    assert len(spans) == 2
    assert spans[0].label == "DRUG"
    assert spans[1].label == "DOSAGE" and spans[1].start_token == 2 and spans[1].end_token == 4


def test_extract_span_at_end_of_sequence():
    spans = extract_entity_spans(["O", "B-DRUG"])
    assert len(spans) == 1
    assert spans[0].start_token == 1 and spans[0].end_token == 2


def test_extract_no_spans():
    assert extract_entity_spans(["O", "O", "O"]) == []


# --- ids_to_label_sequences -----------------------------------------------

def test_ids_to_label_sequences_drops_ignore_index():
    pred_ids = [ids("O", "B-DRUG", "O")]
    label_ids = [[IGNORE_INDEX, LABEL_TO_ID["B-DRUG"], IGNORE_INDEX]]
    true_seqs, pred_seqs = ids_to_label_sequences(pred_ids, label_ids, ID_TO_LABEL)
    assert true_seqs == [["B-DRUG"]]
    assert pred_seqs == [["B-DRUG"]]


# --- compute_metrics (seqeval) --------------------------------------------

def test_compute_metrics_perfect_prediction():
    pred_ids = [ids("O", "B-DRUG", "I-DRUG", "O", "B-DOSAGE")]
    label_ids = [ids("O", "B-DRUG", "I-DRUG", "O", "B-DOSAGE")]
    metrics = compute_metrics(pred_ids, label_ids, ID_TO_LABEL)
    assert metrics["overall"]["precision"] == 1.0
    assert metrics["overall"]["recall"] == 1.0
    assert metrics["overall"]["f1"] == 1.0
    assert "DRUG" in metrics["per_entity"]
    assert "DOSAGE" in metrics["per_entity"]


def test_compute_metrics_missed_entity_lowers_recall():
    pred_ids = [ids("O", "O", "O")]  # missed the drug entirely
    label_ids = [ids("O", "B-DRUG", "O")]
    metrics = compute_metrics(pred_ids, label_ids, ID_TO_LABEL)
    assert metrics["overall"]["recall"] == 0.0


def test_compute_metrics_false_positive_lowers_precision():
    pred_ids = [ids("O", "B-DRUG", "O")]  # predicted a drug that isn't there
    label_ids = [ids("O", "O", "O")]
    metrics = compute_metrics(pred_ids, label_ids, ID_TO_LABEL)
    assert metrics["overall"]["precision"] == 0.0


# --- analyze_errors --------------------------------------------------------

def test_analyze_errors_detects_false_negative():
    true_seqs = [["O", "B-DRUG", "O"]]
    pred_seqs = [["O", "O", "O"]]
    result = analyze_errors(true_seqs, pred_seqs)
    assert result["num_false_negatives"] == 1
    assert result["num_false_positives"] == 0


def test_analyze_errors_detects_false_positive():
    true_seqs = [["O", "O", "O"]]
    pred_seqs = [["O", "B-DRUG", "O"]]
    result = analyze_errors(true_seqs, pred_seqs)
    assert result["num_false_positives"] == 1


def test_analyze_errors_detects_type_mismatch():
    true_seqs = [["B-DRUG", "O"]]
    pred_seqs = [["B-DOSAGE", "O"]]
    result = analyze_errors(true_seqs, pred_seqs)
    assert result["num_type_mismatches"] == 1
    assert result["type_mismatches"][0]["true_label"] == "DRUG"
    assert result["type_mismatches"][0]["predicted_label"] == "DOSAGE"


def test_analyze_errors_perfect_match_has_no_errors():
    seqs = [["O", "B-DRUG", "I-DRUG", "O"]]
    result = analyze_errors(seqs, seqs)
    assert result["num_false_positives"] == 0
    assert result["num_false_negatives"] == 0
    assert result["num_type_mismatches"] == 0
