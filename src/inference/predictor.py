"""Inference engine.

Usage (per spec, Phase 13):

    predictor = Predictor(model=..., tokenizer=..., id_to_label=..., knowledge_base=...)
    result = predictor.predict("Patient should take Napa 500mg twice daily")

Wraps tokenization -> model forward pass -> post-processing into one
reusable object, supporting single prediction, batch prediction, and (via
the same `predict`/`predict_batch` methods) the API layer built on top of
it in Phase 8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.inference.postprocessor import (
    build_structured_output,
    merge_subwords_to_words,
    merge_words_to_entities,
)
from src.knowledge_base.validator import DrugKnowledgeBase
from src.utils.logging import get_logger, redact

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Full inference result for one text, including intermediate detail
    (tokens/labels) as well as the final structured output — per spec,
    Phase 13, which asks for both.
    """

    input_text: str
    tokens: List[str]
    predicted_labels: List[str]
    structured_output: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.input_text,
            "tokens": self.tokens,
            "predicted_labels": self.predicted_labels,
            "entities": self.structured_output["entities"],
        }


class Predictor:
    """Reusable inference pipeline for the trained NER model."""

    def __init__(
        self,
        model,
        tokenizer,
        id_to_label: Dict[int, str],
        knowledge_base: Optional[DrugKnowledgeBase] = None,
        max_length: int = 128,
        device: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.id_to_label = id_to_label
        self.knowledge_base = knowledge_base
        self.max_length = max_length

        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def _run_model(self, text: str):
        """Tokenize + forward pass for one text. Returns raw pieces needed
        by the post-processor: offset_mapping, word_ids, predicted_ids,
        probabilities, and the subword token strings (for the `tokens`
        field of PredictionResult).
        """
        import torch

        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids(batch_index=0)
        offset_mapping = encoding["offset_mapping"][0].tolist()
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1)[0].cpu().tolist()
            predicted_ids = torch.argmax(outputs.logits, dim=-1)[0].cpu().tolist()

        subword_tokens = self.tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])

        return {
            "offset_mapping": offset_mapping,
            "word_ids": word_ids,
            "predicted_ids": predicted_ids,
            "probabilities": probs,
            "subword_tokens": subword_tokens,
        }

    def predict(self, text: str) -> PredictionResult:
        """Run inference on a single piece of prescription text.

        Never logs the raw text at INFO level (see src.utils.logging.redact) —
        this may contain identifiable patient information.
        """
        logger.info("Running prediction on input: %s", redact(text))

        raw = self._run_model(text)

        words = merge_subwords_to_words(
            offset_mapping=raw["offset_mapping"],
            word_ids=raw["word_ids"],
            predicted_ids=raw["predicted_ids"],
            probabilities=raw["probabilities"],
            id_to_label=self.id_to_label,
        )
        entities = merge_words_to_entities(words, text)
        structured = build_structured_output(text, entities, self.knowledge_base)

        predicted_labels = [self.id_to_label[i] for i in raw["predicted_ids"]]

        return PredictionResult(
            input_text=text,
            tokens=raw["subword_tokens"],
            predicted_labels=predicted_labels,
            structured_output=structured,
        )

    def predict_batch(self, texts: List[str]) -> List[PredictionResult]:
        """Run inference on multiple texts. Simple sequential loop for now
        (each call already batches at the tensor level via `predict`'s
        single-example forward pass); a truly batched forward pass can be
        added later if inference throughput becomes a bottleneck.
        """
        return [self.predict(text) for text in texts]
