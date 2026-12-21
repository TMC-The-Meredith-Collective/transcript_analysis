"""Multilingual sentiment with a transformers sequence classifier.

The registered model (see nlp_ta.models) classifies text as negative, neutral
or positive. This module turns its logits into probabilities; aggregation into
overall, per-segment and per-speaker results happens in nlp_ta.analysis.

Inference runs on CPU in float32 unless NLP_TA_DEVICE names another torch
device (for example "cuda"). Inputs longer than the model's limit are
truncated to `max_length` tokens.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from nlp_ta import models
from nlp_ta.errors import ProviderUnavailable

LABELS = ("negative", "neutral", "positive")
_INSTALL_HINT = "Install the model extra with: pip install 'nlp-ta[models]'"


class SentimentModel:
    """A loaded sentiment classifier. Construct through load_sentiment()."""

    def __init__(
        self, spec: models.ModelSpec, path: Path, *, batch_size: int = 16, max_length: int = 512
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.spec = spec
        self._torch = torch
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = torch.device(os.environ.get("NLP_TA_DEVICE", "cpu"))
        self._tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True, dtype=torch.float32
            )
            .to(self._device)
            .eval()
        )
        id2label = {int(i): str(label).lower() for i, label in self._model.config.id2label.items()}
        if sorted(id2label.values()) != sorted(LABELS):
            raise ProviderUnavailable(
                "model_labels_unsupported",
                f"The sentiment model's labels are not {', '.join(LABELS)}.",
            )
        self._labels = [id2label[i] for i in range(len(id2label))]

    def probabilities(self, texts: Sequence[str]) -> list[dict[str, float]]:
        """Label probabilities for each text, in input order."""
        torch = self._torch
        results: list[dict[str, float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                batch = list(texts[start : start + self._batch_size])
                encoded: dict[str, Any] = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                inputs = {
                    key: value.to(self._device)
                    for key, value in encoded.items()
                    if key in {"input_ids", "attention_mask"}
                }
                probabilities = torch.softmax(self._model(**inputs).logits.float(), dim=-1)
                for row in probabilities.cpu().tolist():
                    results.append(dict(zip(self._labels, row, strict=True)))
        return results


@cache
def load_sentiment() -> SentimentModel:
    """The sentiment model, loaded once per process.

    Raises ProviderUnavailable when the model extra is not installed or the
    model has not been fetched; failures are not cached, so a model fetched
    later is picked up.
    """
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        raise ProviderUnavailable(
            "models_extra_missing", f"Sentiment needs torch and transformers. {_INSTALL_HINT}"
        ) from None
    spec, path = models.require("sentiment")
    return SentimentModel(spec, path)
