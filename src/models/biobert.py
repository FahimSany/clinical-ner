"""BioBERT-specific helpers.

The generic model_factory.build_model() handles BioBERT the same way it
handles every other registered model (config-driven, no special-casing).
This module exists as the documented, discoverable entry point for the
project's primary baseline model, per the project structure spec, and for
any BioBERT-specific notes that don't belong in the generic factory.
"""

from __future__ import annotations

from typing import Optional

from src.models.model_factory import LoadedModel, build_model
from src.utils.config import ModelConfig

BIOBERT_MODEL_KEY = "biobert"


def build_biobert_model(
    config: Optional[ModelConfig] = None, local_files_only: bool = False
) -> LoadedModel:
    """Build the primary BioBERT baseline model + tokenizer.

    BioBERT (dmis-lab/biobert-v1.1) is pretrained on PubMed abstracts and
    PMC full-text articles. It is English-only — per the project's
    multilingual strategy (Phase 7 / configs/model.yaml -> mbert, xlmr),
    do not assume it performs well on Bangla or Bangla-English code-mixed
    text without evaluation.
    """
    return build_model(model_key=BIOBERT_MODEL_KEY, config=config, local_files_only=local_files_only)
