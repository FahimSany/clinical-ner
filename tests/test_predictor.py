"""Integration test for src/inference/predictor.py.

As with test_trainer_integration.py, this uses a tiny randomly-initialized
BertForTokenClassification (no network access to real BioBERT in this
sandbox — see README). This proves predict()'s plumbing — tokenization,
forward pass, offset mapping, subword merging, entity merging, knowledge
base validation — is wired correctly end-to-end. It does not (and can't,
with random weights) prove real prediction accuracy.
"""

import pytest

from src.knowledge_base.validator import DrugKnowledgeBase
from src.inference.predictor import Predictor
from src.data.dataset import build_label_maps
from src.utils.config import DatasetConfig


@pytest.fixture(scope="module")
def fast_tokenizer():
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    config = DatasetConfig()
    tokenizer_path = config.external_dir / "test_tokenizer" / "tokenizer.json"
    if not tokenizer_path.exists():
        pytest.skip(f"Local test tokenizer not found at {tokenizer_path}")

    raw = Tokenizer.from_file(str(tokenizer_path))
    return PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )


@pytest.fixture(scope="module")
def tiny_model(fast_tokenizer):
    from transformers import BertConfig, BertForTokenClassification

    config = DatasetConfig()
    labels = config.labels

    bert_config = BertConfig(
        vocab_size=fast_tokenizer.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=len(labels),
    )
    return BertForTokenClassification(bert_config)


@pytest.fixture(scope="module")
def id_maps():
    config = DatasetConfig()
    return build_label_maps(config.labels)


@pytest.fixture(scope="module")
def kb():
    return DrugKnowledgeBase.from_config()


def test_predict_runs_and_returns_expected_shape(tiny_model, fast_tokenizer, id_maps, kb):
    label_to_id, id_to_label = id_maps
    predictor = Predictor(
        model=tiny_model, tokenizer=fast_tokenizer, id_to_label=id_to_label,
        knowledge_base=kb, max_length=32, device="cpu",
    )
    result = predictor.predict("Napa 500mg twice daily")

    assert result.input_text == "Napa 500mg twice daily"
    assert len(result.tokens) > 0
    assert len(result.predicted_labels) == len(result.tokens)
    assert "input_text" in result.structured_output
    assert "entities" in result.structured_output
    # every predicted_labels entry must be a real tag string
    assert all(isinstance(l, str) for l in result.predicted_labels)


def test_predict_to_dict_shape(tiny_model, fast_tokenizer, id_maps, kb):
    label_to_id, id_to_label = id_maps
    predictor = Predictor(
        model=tiny_model, tokenizer=fast_tokenizer, id_to_label=id_to_label,
        knowledge_base=kb, max_length=32, device="cpu",
    )
    result = predictor.predict("Ace 500mg")
    d = result.to_dict()
    assert set(d.keys()) == {"text", "tokens", "predicted_labels", "entities"}


def test_predict_batch_returns_one_result_per_text(tiny_model, fast_tokenizer, id_maps, kb):
    label_to_id, id_to_label = id_maps
    predictor = Predictor(
        model=tiny_model, tokenizer=fast_tokenizer, id_to_label=id_to_label,
        knowledge_base=kb, max_length=32, device="cpu",
    )
    texts = ["Napa 500mg", "Ace 500mg", "Cloxacillin 500 mg/vial"]
    results = predictor.predict_batch(texts)
    assert len(results) == 3
    assert [r.input_text for r in results] == texts


def test_predict_without_knowledge_base_still_runs(tiny_model, fast_tokenizer, id_maps):
    label_to_id, id_to_label = id_maps
    predictor = Predictor(
        model=tiny_model, tokenizer=fast_tokenizer, id_to_label=id_to_label,
        knowledge_base=None, max_length=32, device="cpu",
    )
    result = predictor.predict("Napa 500mg")
    assert result.structured_output["input_text"] == "Napa 500mg"


def test_predict_with_forced_predictions_produces_correct_entities(
    tiny_model, fast_tokenizer, id_maps, kb, monkeypatch
):
    """Since the tiny model has random weights, its real predictions are
    meaningless. To verify the *pipeline's* correctness end-to-end (not
    just that it runs without crashing), monkeypatch the model's forward
    pass to return deterministic logits that should decode to "Napa" as
    DRUG. This is the strongest test available without real trained
    weights or network access.
    """
    import torch

    label_to_id, id_to_label = id_maps

    encoding = fast_tokenizer("Napa 500mg", return_offsets_mapping=True, return_tensors="pt")
    seq_len = encoding["input_ids"].shape[1]
    word_ids = encoding.word_ids(batch_index=0)

    num_labels = len(label_to_id)
    forced_logits = torch.zeros(1, seq_len, num_labels)
    target_tags = []
    for wid in word_ids:
        if wid is None:
            target_tags.append("O")
        elif wid == 0:
            target_tags.append("B-DRUG")
        else:
            target_tags.append("B-DOSAGE")

    for i, tag in enumerate(target_tags):
        forced_logits[0, i, label_to_id[tag]] = 10.0  # large logit -> near-1.0 softmax prob

    class FakeOutput:
        logits = forced_logits

    def fake_forward(*args, **kwargs):
        return FakeOutput()

    predictor = Predictor(
        model=tiny_model, tokenizer=fast_tokenizer, id_to_label=id_to_label,
        knowledge_base=kb, max_length=32, device="cpu",
    )
    monkeypatch.setattr(predictor.model, "forward", fake_forward)
    monkeypatch.setattr(predictor.model, "__call__", fake_forward)

    result = predictor.predict("Napa 500mg")
    entities = result.structured_output["entities"]

    drug_entities = [e for e in entities if e["type"] == "DRUG"]
    dosage_entities = [e for e in entities if e["type"] == "DOSAGE"]

    assert len(drug_entities) == 1
    assert drug_entities[0]["text"] == "Napa"
    assert drug_entities[0]["validated"] is True
    assert drug_entities[0]["matched_database_entry"]["brand_name"] == "Napa"

    assert len(dosage_entities) == 1
    assert dosage_entities[0]["text"] == "500mg"
    assert dosage_entities[0]["validated"] is True
