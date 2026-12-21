"""Names, addresses and other entities with two pinned GLiNER models.

Decision 0003. Redaction runs both models over the original text and takes
the union of their "person" and "address" spans at threshold 0.3: the PII
model (E3-JSI/gliner-multi-pii-domains-v1) and the general multilingual one
(urchade/gliner_multi-v2.1). The entities stage runs the general model over
the redacted text for organisations, locations, products, dates and amounts.

Both models share one tokenizer, the one saved with the PII model: it gives
the general model identical token ids and predictions. GLiNER builds the
mDeBERTa encoder from its pinned configuration (entities-backbone-config) and
loads each model's own weights, so nothing is downloaded at run time.

GLiNER's own word splitter separates words on \\w, which treats a whole run
of Japanese or Chinese as one word and cuts Hindi words at their vowel signs,
so the models found nothing in those languages. WordSplitter makes each CJK
character a word and keeps Devanagari marks inside theirs.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from nlp_ta import models
from nlp_ta.errors import ProviderUnavailable

__all__ = ["Detection", "EntityModels", "ProviderUnavailable", "WordSplitter", "load_entity_models"]

PII_MODEL, GENERAL_MODEL, BACKBONE = "entities-pii", "entities-general", "entities-backbone-config"
_INSTALL_HINT = "Install the model extra with: pip install 'nlp-ta[models]'"

_CJK = "぀-ヿ㐀-鿿豈-﫿"
_DEVANAGARI_MARKS = "ऀ-ःऺ-ॏ॑-ॗॢॣ"
_WORD = rf"(?:[^\W{_CJK}]|[{_DEVANAGARI_MARKS}])"
_WORDS = re.compile(rf"[{_CJK}]|{_WORD}+(?:[-_]{_WORD}+)*|\S")

# GLiNER reads at most 384 words per text; longer texts are read in
# overlapping windows so nothing past the limit goes unread.
WINDOW_WORDS = 200
WINDOW_OVERLAP = 50


class WordSplitter:
    """GLiNER's word splitter interface: yields (word, start, end)."""

    def __call__(self, text: str) -> Iterator[tuple[str, int, int]]:
        for match in _WORDS.finditer(text):
            yield match.group(), match.start(), match.end()


def windows(
    text: str, size: int = WINDOW_WORDS, overlap: int = WINDOW_OVERLAP
) -> list[tuple[int, int]]:
    """Character ranges of overlapping windows of at most `size` words."""
    words = [(start, end) for _, start, end in WordSplitter()(text)]
    if len(words) <= size:
        return [(0, len(text))]
    ranges = []
    first = 0
    while True:
        last = min(first + size, len(words)) - 1
        start = 0 if first == 0 else words[first][0]
        end = len(text) if last == len(words) - 1 else words[last][1]
        ranges.append((start, end))
        if last == len(words) - 1:
            return ranges
        first += size - overlap


@dataclass(frozen=True)
class Detection:
    start: int
    end: int
    label: str
    score: float


class EntityModels:
    """The two loaded GLiNER models. Construct through load_entity_models()."""

    def __init__(self, pii: Any, general: Any) -> None:
        self._pii = pii
        self._general = general
        self.revision = "+".join(
            models.REGISTRY[name].revision[:12] for name in (PII_MODEL, GENERAL_MODEL)
        )

    def find(
        self, text: str, labels: Sequence[str], threshold: float, *, general_only: bool = False
    ) -> list[Detection]:
        """Spans of the given labels from both models (or the general one), deduplicated."""
        best: dict[tuple[int, int, str], float] = {}
        chosen = (self._general,) if general_only else (self._pii, self._general)
        for start, end in windows(text):
            chunk = text[start:end]
            if not chunk.strip():
                continue
            for model in chosen:
                for found in model.predict_entities(chunk, list(labels), threshold=threshold):
                    key = (start + found["start"], start + found["end"], found["label"])
                    best[key] = max(best.get(key, 0.0), float(found["score"]))
        return [Detection(s, e, label, score) for (s, e, label), score in sorted(best.items())]


@cache
def load_entity_models() -> EntityModels:
    """Both models, loaded once per process.

    Raises ProviderUnavailable when the models extra is missing or a model
    has not been fetched; failures are not cached.
    """
    try:
        import gliner  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        raise ProviderUnavailable(
            "models_extra_missing", f"Entity models need gliner and torch. {_INSTALL_HINT}"
        ) from None
    names = (PII_MODEL, GENERAL_MODEL, BACKBONE)
    if not all(models.is_present(models.REGISTRY[name]) for name in names):
        raise ProviderUnavailable(
            "model_not_downloaded",
            f"The entity models are not downloaded. Run: nlp-ta models fetch {' '.join(names)}",
        )
    _, pii_dir = models.require(PII_MODEL)
    _, general_dir = models.require(GENERAL_MODEL)
    _, backbone_dir = models.require(BACKBONE)
    device = os.environ.get("NLP_TA_DEVICE", "cpu")
    pii = _load(pii_dir, tokenizer_dir=pii_dir, backbone_dir=backbone_dir, device=device)
    general = _load(general_dir, tokenizer_dir=pii_dir, backbone_dir=backbone_dir, device=device)
    return EntityModels(pii, general)


def _load(model_dir, *, tokenizer_dir, backbone_dir, device: str) -> Any:
    """Build a GLiNER model from local files only.

    GLiNER.from_pretrained resolves the encoder and, for the general model,
    the tokenizer by Hub name. These are the same steps with local paths, on
    GLiNER 0.2.x's class methods; the result matches from_pretrained exactly
    (decision 0003).
    """
    import torch
    from gliner import GLiNER
    from transformers import AutoTokenizer

    config_file = model_dir / "gliner_config.json"
    raw: Mapping[str, Any] = json.loads(config_file.read_text(encoding="utf-8"))
    cls = GLiNER._get_gliner_class(GLiNER._config_from_dict(dict(raw)))
    config = cls._load_config(config_file, model_name=str(backbone_dir))
    tokenizer = cls._set_tokenizer_spec_tokens(
        AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    )
    model = cls(config, tokenizer=tokenizer, backbone_from_pretrained=False, local_files_only=True)
    cls._resize_token_embeddings(model, config, tokenizer, True)
    state = cls._load_state_dict(model_dir / "model.safetensors", "cpu")
    missing, unexpected = model.model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ProviderUnavailable(
            "model_incomplete", "An entity model's weights do not match its configuration."
        )
    model.data_processor.words_splitter = WordSplitter()
    model.to(torch.device(device))
    model.eval()
    return model
