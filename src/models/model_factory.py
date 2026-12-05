"""Model factory.

Builds a `AutoModelForTokenClassification` + `AutoTokenizer` pair for
whichever model is configured as `active_model` in configs/model.yaml (or
an explicitly requested model key). This is the single place that knows
how to go from a config key -> a loaded model/tokenizer, so
src/training/trainer.py and src/inference/predictor.py never hardcode a
model name.

Note on offline/sandboxed environments: `from_pretrained` downloads
weights from huggingface.co on first use. In network-restricted
environments (see README "Known limitation"), pass `local_files_only=True`
if you've pre-downloaded a model, or use `build_model_from_local_config`
to build an untrained model from a `AutoConfig`/`BertConfig` for pipeline
testing without network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from src.utils.config import ModelConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LoadedModel:
    model: Any  # transformers.PreTrainedModel
    tokenizer: Any  # transformers.PreTrainedTokenizerFast
    model_key: str
    pretrained_name: str
    num_labels: int


def build_model(
    model_key: Optional[str] = None,
    config: Optional[ModelConfig] = None,
    local_files_only: bool = False,
) -> LoadedModel:
    """Build a token classification model + tokenizer for the given model key.

    Args:
        model_key: Which entry under configs/model.yaml -> models to load
            (e.g. "biobert", "mbert", "xlmr", "clinicalbert"). Defaults to
            the configured `active_model`.
        config: A ModelConfig instance; loaded from configs/model.yaml if
            not provided.
        local_files_only: Passed through to from_pretrained(); set True to
            force loading from a local cache without attempting a network
            request (useful once you've pre-downloaded the model).

    Returns:
        LoadedModel bundling the model, tokenizer, and metadata.

    Raises:
        KeyError: If model_key is not registered in configs/model.yaml.
    """
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    config = config or ModelConfig()
    model_key = model_key or config.active_model_key

    try:
        model_cfg = config.model(model_key)
    except KeyError as e:
        raise KeyError(
            f"Model key '{model_key}' is not registered in configs/model.yaml -> models. "
            f"Available keys: {list(config.raw['models'].keys())}"
        ) from e

    pretrained_name = model_cfg["pretrained_name"]
    num_labels = config.num_labels

    logger.info("Loading model '%s' (%s), num_labels=%d", model_key, pretrained_name, num_labels)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name, local_files_only=local_files_only)
    model = AutoModelForTokenClassification.from_pretrained(
        pretrained_name,
        num_labels=num_labels,
        local_files_only=local_files_only,
    )

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        model_key=model_key,
        pretrained_name=pretrained_name,
        num_labels=num_labels,
    )


def list_available_models(config: Optional[ModelConfig] = None) -> Dict[str, str]:
    """Return {model_key: pretrained_name} for every model registered in config."""
    config = config or ModelConfig()
    return {key: entry["pretrained_name"] for key, entry in config.raw["models"].items()}
