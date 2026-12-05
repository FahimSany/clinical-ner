"""Unit tests for src/data/dataset.py subword label alignment.

Two layers of testing:
1. Pure alignment logic (`align_labels_with_tokens`) tested against
   hand-built word_ids sequences — no tokenizer/model dependency at all.
2. End-to-end tokenization + alignment (`tokenize_and_align_record`)
   tested against a real Hugging Face fast tokenizer. Note: the actual
   BioBERT tokenizer (dmis-lab/biobert-v1.1) requires downloading from
   huggingface.co, which this sandbox cannot reach. We instead use a small
   WordPiece tokenizer trained locally on our synthetic corpus
   (data/external/test_tokenizer/), purely so subword splitting is real
   and not mocked. The alignment code itself is tokenizer-agnostic (it
   only relies on the standard `word_ids()` API every HF fast tokenizer
   exposes), so this exercises the exact same code path that will run
   against real BioBERT once you have network access (e.g. on Colab).
"""

import pytest

from src.data.bio_converter import convert_record_to_bio
from src.data.dataset import (
    IGNORE_INDEX,
    align_labels_with_tokens,
    build_label_maps,
    tokenize_and_align_record,
)
from src.utils.config import DatasetConfig

LABELS = ["O", "B-DRUG", "I-DRUG", "B-DOSAGE", "I-DOSAGE"]
LABEL_TO_ID, ID_TO_LABEL = build_label_maps(LABELS)
LABEL_MAPPING = {"DRUG": "DRUG", "DOSAGE": "DOSAGE"}


# --- build_label_maps -----------------------------------------------------

def test_build_label_maps_round_trips():
    label_to_id, id_to_label = build_label_maps(LABELS)
    for label in LABELS:
        assert id_to_label[label_to_id[label]] == label


# --- align_labels_with_tokens (pure logic, hand-built word_ids) ----------

def test_special_tokens_get_ignore_index():
    # [CLS] word 0 word 1 [SEP]
    word_ids = [None, 0, 1, None]
    word_tags = ["B-DRUG", "O"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [IGNORE_INDEX, LABEL_TO_ID["B-DRUG"], LABEL_TO_ID["O"], IGNORE_INDEX]


def test_padding_gets_ignore_index():
    word_ids = [None, 0, None, None, None]  # [CLS] word [SEP] [PAD] [PAD]
    word_tags = ["B-DRUG"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [IGNORE_INDEX, LABEL_TO_ID["B-DRUG"], IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]


def test_single_subword_word_keeps_its_tag():
    # word 0 is one subword, tagged B-DRUG
    word_ids = [None, 0, None]
    word_tags = ["B-DRUG"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned[1] == LABEL_TO_ID["B-DRUG"]


def test_multi_subword_word_first_piece_is_B_rest_are_I():
    # "Amoxicillin" (word 0, tag B-DRUG) splits into 3 subwords
    word_ids = [None, 0, 0, 0, None]
    word_tags = ["B-DRUG"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [
        IGNORE_INDEX,
        LABEL_TO_ID["B-DRUG"],
        LABEL_TO_ID["I-DRUG"],
        LABEL_TO_ID["I-DRUG"],
        IGNORE_INDEX,
    ]


def test_multi_subword_word_with_I_tag_stays_I():
    # word 0 = "Hydrochloride" continuing a multi-word drug, tag I-DRUG,
    # split into 2 subwords -> both should be I-DRUG.
    word_ids = [None, 0, 0, None]
    word_tags = ["I-DRUG"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [IGNORE_INDEX, LABEL_TO_ID["I-DRUG"], LABEL_TO_ID["I-DRUG"], IGNORE_INDEX]


def test_outside_tag_continuation_stays_outside():
    word_ids = [None, 0, 0, None]
    word_tags = ["O"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [IGNORE_INDEX, LABEL_TO_ID["O"], LABEL_TO_ID["O"], IGNORE_INDEX]


def test_dosage_expression_multi_subword_alignment():
    # "500mg" (word 0, tag B-DOSAGE) splits into 2 subwords
    word_ids = [None, 0, 0, None]
    word_tags = ["B-DOSAGE"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [
        IGNORE_INDEX,
        LABEL_TO_ID["B-DOSAGE"],
        LABEL_TO_ID["I-DOSAGE"],
        IGNORE_INDEX,
    ]


def test_mixed_sentence_multiple_words_some_split_some_not():
    # tokens: ["Take", "Amoxicillin", "500mg"], tags: ["O","B-DRUG","B-DOSAGE"]
    # "Take" -> 1 subword, "Amoxicillin" -> 2 subwords, "500mg" -> 1 subword
    word_ids = [None, 0, 1, 1, 2, None]
    word_tags = ["O", "B-DRUG", "B-DOSAGE"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned == [
        IGNORE_INDEX,
        LABEL_TO_ID["O"],
        LABEL_TO_ID["B-DRUG"],
        LABEL_TO_ID["I-DRUG"],
        LABEL_TO_ID["B-DOSAGE"],
        IGNORE_INDEX,
    ]


def test_out_of_range_word_id_is_defensively_ignored():
    word_ids = [None, 0, 5, None]  # word_id 5 doesn't exist in word_tags
    word_tags = ["B-DRUG"]
    aligned = align_labels_with_tokens(word_ids, word_tags, LABEL_TO_ID)
    assert aligned[2] == IGNORE_INDEX


# --- End-to-end with a real (locally trained) fast tokenizer --------------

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
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


def test_real_tokenizer_splits_amoxicillin_into_subwords(fast_tokenizer):
    # Sanity check that our local tokenizer genuinely subword-splits this
    # word, so the alignment test below is exercising a real split, not a
    # no-op. (Real BioBERT similarly splits "Amoxicillin" -> "Amoxi"/"##cillin".)
    tokens = fast_tokenizer.tokenize("Amoxicillin")
    assert len(tokens) > 1, f"Expected multi-piece split, got {tokens}"


def test_end_to_end_alignment_on_split_drug_name(fast_tokenizer):
    text = "Amoxicillin 500mg twice daily"
    bio = convert_record_to_bio(
        text,
        entities=[{"start": 0, "end": 11, "label": "DRUG"}, {"start": 12, "end": 17, "label": "DOSAGE"}],
        label_mapping=LABEL_MAPPING,
    )
    aligned = tokenize_and_align_record(
        tokenizer=fast_tokenizer,
        tokens=bio.tokens,
        tags=bio.tags,
        label_to_id=LABEL_TO_ID,
        max_length=32,
    )

    # Reconstruct (subword_token, label) pairs, skipping ignored positions.
    subwords = fast_tokenizer.convert_ids_to_tokens(aligned.input_ids)
    visible = [
        (tok, ID_TO_LABEL[lab])
        for tok, lab in zip(subwords, aligned.labels)
        if lab != IGNORE_INDEX
    ]

    # The DRUG entity's first subword must be B-DRUG, every subsequent
    # subword of that same word must be I-DRUG.
    drug_labels = [lab for _, lab in visible if lab in ("B-DRUG", "I-DRUG")]
    assert drug_labels[0] == "B-DRUG"
    assert all(lab == "I-DRUG" for lab in drug_labels[1:])
    assert len(drug_labels) > 1  # confirms it actually was split

    # "twice" and "daily" (both O) must not be labeled as entities.
    o_count = sum(1 for _, lab in visible if lab == "O")
    assert o_count >= 2


def test_end_to_end_output_length_matches_max_length(fast_tokenizer):
    bio = convert_record_to_bio("Napa 500mg", [], LABEL_MAPPING)
    aligned = tokenize_and_align_record(
        tokenizer=fast_tokenizer, tokens=bio.tokens, tags=bio.tags,
        label_to_id=LABEL_TO_ID, max_length=16,
    )
    assert len(aligned.input_ids) == 16
    assert len(aligned.attention_mask) == 16
    assert len(aligned.labels) == 16


def test_padding_positions_are_ignore_index_end_to_end(fast_tokenizer):
    bio = convert_record_to_bio("Napa", [{"start": 0, "end": 4, "label": "DRUG"}], LABEL_MAPPING)
    aligned = tokenize_and_align_record(
        tokenizer=fast_tokenizer, tokens=bio.tokens, tags=bio.tags,
        label_to_id=LABEL_TO_ID, max_length=16,
    )
    # attention_mask==0 positions (padding) must all have label IGNORE_INDEX
    for mask, label in zip(aligned.attention_mask, aligned.labels):
        if mask == 0:
            assert label == IGNORE_INDEX


def test_tokens_tags_length_mismatch_raises():
    with pytest.raises(ValueError):
        tokenize_and_align_record(
            tokenizer=None, tokens=["a", "b"], tags=["O"], label_to_id=LABEL_TO_ID,
        )
