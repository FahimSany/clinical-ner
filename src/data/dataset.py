"""Subword tokenization and label alignment.

BioBERT (and any WordPiece/BPE model) splits words into subword pieces,
e.g. "Amoxicillin" -> ["Amoxi", "##cillin"]. The word-level BIO tags
produced by bio_converter.py must be re-aligned onto these subword pieces
before training.

Alignment rules (per project spec):
- First subword of a word keeps that word's original tag (B- stays B-).
- Subsequent subwords of the same word become I- (even if the word's own
  tag was B-), so a split "B-DRUG" word becomes "B-DRUG" then "I-DRUG".
- Special tokens ([CLS], [SEP], [PAD]) get the ignore-index -100, excluded
  from the loss.
- Padding tokens get -100 as well.

This module is tokenizer-agnostic: it works with any Hugging Face
`PreTrainedTokenizerFast` because it relies only on the standard
`word_ids()` method that fast tokenizers expose — the same mechanism
works whether the active model is BioBERT, mBERT, or XLM-RoBERTa.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from src.utils.logging import get_logger

logger = get_logger(__name__)

IGNORE_INDEX = -100


@dataclass
class AlignedEncoding:
    """One tokenized-and-aligned example, ready for a PyTorch DataLoader."""

    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]
    word_ids: List[Optional[int]]


def align_labels_with_tokens(
    word_ids: Sequence[Optional[int]],
    word_tags: Sequence[str],
    label_to_id: Dict[str, int],
) -> List[int]:
    """Align word-level BIO tags onto subword tokens using word_ids().

    Args:
        word_ids: Output of `BatchEncoding.word_ids(batch_index)` — one
            entry per subword token, either the index of the source word
            or None for special tokens.
        word_tags: The word-level BIO tags (one per original word), as
            produced by bio_converter.convert_record_to_bio(...).tags.
        label_to_id: Mapping from tag string (e.g. "B-DRUG") to integer id.

    Returns:
        A list of label ids, one per subword token, the same length as
        `word_ids`. Special tokens and any word_id out of range get
        IGNORE_INDEX (-100).
    """
    aligned: List[int] = []
    previous_word_id: Optional[int] = None

    for word_id in word_ids:
        if word_id is None:
            aligned.append(IGNORE_INDEX)
        elif word_id >= len(word_tags):
            # Defensive: shouldn't happen if tokens/tags are in sync, but
            # never silently mis-align — flag it and ignore this position.
            logger.warning(
                "word_id %d out of range for word_tags of length %d; assigning IGNORE_INDEX.",
                word_id,
                len(word_tags),
            )
            aligned.append(IGNORE_INDEX)
        elif word_id != previous_word_id:
            # First subword of a new word: keep its original tag.
            aligned.append(label_to_id[word_tags[word_id]])
        else:
            # Subsequent subword of the same word: force I- continuation.
            tag = word_tags[word_id]
            if tag.startswith("B-") or tag.startswith("I-"):
                continuation_tag = "I-" + tag[2:]
                aligned.append(label_to_id.get(continuation_tag, label_to_id[tag]))
            else:
                # "O" stays "O" for continuation subwords too.
                aligned.append(label_to_id[tag])
        previous_word_id = word_id

    return aligned


def build_label_maps(labels: Sequence[str]) -> tuple[Dict[str, int], Dict[int, str]]:
    """Build label<->id maps from an ordered list of tag strings."""
    label_to_id = {label: i for i, label in enumerate(labels)}
    id_to_label = {i: label for label, i in label_to_id.items()}
    return label_to_id, id_to_label


def tokenize_and_align_record(
    tokenizer: Any,
    tokens: Sequence[str],
    tags: Sequence[str],
    label_to_id: Dict[str, int],
    max_length: int = 128,
) -> AlignedEncoding:
    """Tokenize a single pre-word-tokenized record and align its labels.

    Args:
        tokenizer: A Hugging Face fast tokenizer (PreTrainedTokenizerFast).
        tokens: Word-level tokens (BIORecord.tokens).
        tags: Word-level BIO tags (BIORecord.tags), same length as tokens.
        label_to_id: Tag string -> integer id mapping.
        max_length: Max sequence length; longer sequences are truncated.

    Returns:
        AlignedEncoding with input_ids, attention_mask, labels, word_ids.
    """
    if len(tokens) != len(tags):
        raise ValueError(f"tokens ({len(tokens)}) and tags ({len(tags)}) must be the same length.")

    encoding = tokenizer(
        list(tokens),
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )
    word_ids = encoding.word_ids(batch_index=0)
    labels = align_labels_with_tokens(word_ids, tags, label_to_id)

    return AlignedEncoding(
        input_ids=encoding["input_ids"],
        attention_mask=encoding["attention_mask"],
        labels=labels,
        word_ids=word_ids,
    )


class NERDataset:
    """PyTorch Dataset wrapping tokenized-and-aligned NER examples.

    Kept dependency-light: imports torch lazily inside __getitem__/__init__
    so the rest of the data pipeline (preprocessing, BIO conversion) can be
    used and tested without torch installed.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        label_to_id: Dict[str, int],
        max_length: int = 128,
    ):
        """
        Args:
            records: List of dicts with "tokens" and "tags" keys, as
                produced by src.data.preprocessing (bio_record_to_dict output,
                loaded back via load_processed_dataset()).
            tokenizer: A Hugging Face fast tokenizer.
            label_to_id: Tag string -> integer id mapping.
            max_length: Max sequence length.
        """
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.max_length = max_length
        self.encodings: List[AlignedEncoding] = [
            tokenize_and_align_record(
                tokenizer=tokenizer,
                tokens=r["tokens"],
                tags=r["tags"],
                label_to_id=label_to_id,
                max_length=max_length,
            )
            for r in records
        ]

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        import torch

        enc = self.encodings[idx]
        return {
            "input_ids": torch.tensor(enc.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc.attention_mask, dtype=torch.long),
            "labels": torch.tensor(enc.labels, dtype=torch.long),
        }
