"""Sentiment: aggregation, pipeline wiring, and the real provider on a tiny local model."""

import sys
from datetime import UTC, datetime

import pytest

from nlp_ta import analysis, models
from nlp_ta.errors import ProviderUnavailable
from nlp_ta.pipeline import analyze_text
from nlp_ta.providers import sentiment as provider
from nlp_ta.schema import SentimentLabel
from nlp_ta.stages import Stage, StageStatus

SPEC = models.REGISTRY["sentiment"]


class KeywordModel:
    """Stand-in for the classifier: negative, positive or neutral by keyword."""

    spec = SPEC

    def __init__(self):
        self.seen = []

    def probabilities(self, texts):
        self.seen.extend(texts)
        out = []
        for text in texts:
            lowered = text.lower()
            if "terrible" in lowered or "furchtbar" in lowered:
                out.append({"negative": 0.9, "neutral": 0.08, "positive": 0.02})
            elif "great" in lowered or "thanks" in lowered:
                out.append({"negative": 0.05, "neutral": 0.15, "positive": 0.8})
            else:
                out.append({"negative": 0.1, "neutral": 0.8, "positive": 0.1})
        return out


@pytest.fixture
def keyword_model(monkeypatch):
    model = KeywordModel()
    monkeypatch.setattr(provider, "load_sentiment", lambda: model)
    return model


def test_single_text_score_uses_the_model(keyword_model):
    score = analysis.sentiment("Der Service ist furchtbar.", "de")
    assert score.label is SentimentLabel.NEGATIVE
    assert score.polarity == pytest.approx(-0.88)
    assert score.confidence == pytest.approx(0.9)


def test_result_weights_long_segments_and_cites_evidence(keyword_model):
    segments = [
        (0, "Agent", "Hello, how can I help you today?"),
        (1, "Customer", "The service has been terrible for weeks and nobody fixes my line."),
        (2, "Customer", "Thanks."),
        (3, "Customer", "[PHONE]"),
    ]
    result = analysis.sentiment_result(segments, "en")
    assert result.overall.label is SentimentLabel.NEGATIVE
    assert [s.segment_index for s in result.by_segment] == [0, 1, 2]
    assert result.evidence_segments == (1,)
    assert result.by_speaker["Customer"].label is SentimentLabel.NEGATIVE
    assert result.by_speaker["Agent"].label is SentimentLabel.NEUTRAL
    # Placeholders never reach the model.
    assert not any("PHONE" in text for text in keyword_model.seen)


def test_result_with_nothing_to_score_is_skipped(keyword_model):
    with pytest.raises(ProviderUnavailable) as caught:
        analysis.sentiment_result([(0, None, "[EMAIL]")], "en")
    assert caught.value.code == "nothing_to_score"


def test_pipeline_completes_sentiment_with_model_provenance(keyword_model):
    result = analyze_text(
        "Agent: Hello.\nCustomer: This is terrible.\nCustomer: Thanks anyway.\n",
        source_format="txt",
        clock=lambda: datetime(2026, 11, 29, tzinfo=UTC),
    )
    assert result.stage_status[Stage.SENTIMENT] is StageStatus.COMPLETED
    assert result.sentiment.overall.label is SentimentLabel.NEGATIVE
    entry = next(p for p in result.provenance if p.stage is Stage.SENTIMENT)
    assert (entry.provider, entry.model, entry.model_revision) == (
        "transformers-sentiment",
        SPEC.repo_id,
        SPEC.revision,
    )


def test_pipeline_skips_sentiment_with_the_fix_when_the_model_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    provider.load_sentiment.cache_clear()
    result = analyze_text("Agent: The service is terrible.\n", source_format="txt")
    assert result.stage_status[Stage.SENTIMENT] is StageStatus.SKIPPED
    warning = next(w for w in result.warnings if w.stage is Stage.SENTIMENT)
    assert warning.code in {"models_extra_missing", "model_not_downloaded"}
    assert "nlp-ta" in warning.message


def test_missing_model_extra_is_reported(monkeypatch):
    provider.load_sentiment.cache_clear()
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ProviderUnavailable) as caught:
        provider.load_sentiment()
    assert caught.value.code == "models_extra_missing"
    provider.load_sentiment.cache_clear()


# The real provider, on a tiny randomly initialised ModernBERT saved locally.
# These run wherever the models extra is installed (and in the models CI job);
# no download happens.


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, pre_tokenizers
    from tokenizers import models as tok_models

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "service", "is", "terrible", "great", "ok"]
    tokenizer = Tokenizer(
        tok_models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=64,
    )
    config = transformers.ModernBertConfig(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=64,
        global_attn_every_n_layers=1,
        local_attention=16,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        cls_token_id=2,
        sep_token_id=3,
        num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id={"negative": 0, "neutral": 1, "positive": 2},
    )
    torch.manual_seed(0)
    model = transformers.ModernBertForSequenceClassification(config)
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    path = models.model_path(SPEC)
    path.mkdir(parents=True)
    model.save_pretrained(path)
    fast.save_pretrained(path)
    (path / ".nlp_ta_complete").write_text(SPEC.revision, encoding="utf-8")
    provider.load_sentiment.cache_clear()
    yield provider.load_sentiment()
    provider.load_sentiment.cache_clear()


def test_tiny_model_loads_locally_and_returns_probabilities(tiny_model):
    texts = ["the service is terrible", "great", "ok ok ok"] * 7  # crosses a batch boundary
    rows = tiny_model.probabilities(texts)
    assert len(rows) == len(texts)
    for row in rows:
        assert set(row) == {"negative", "neutral", "positive"}
        assert sum(row.values()) == pytest.approx(1.0, abs=1e-5)
    assert rows[0] == rows[3]  # deterministic


def test_tiny_model_truncates_long_input(tiny_model):
    (row,) = tiny_model.probabilities(["the service is terrible " * 500])
    assert sum(row.values()) == pytest.approx(1.0, abs=1e-5)


def test_tiny_model_runs_through_the_pipeline(tiny_model):
    result = analyze_text(
        "Agent: the service is terrible\nCustomer: great\n", source_format="txt", language="en"
    )
    assert result.stage_status[Stage.SENTIMENT] is StageStatus.COMPLETED
    assert len(result.sentiment.by_segment) == 2


def test_model_with_other_labels_is_refused(tiny_model, tmp_path):
    transformers = pytest.importorskip("transformers")
    path = models.model_path(SPEC)
    config = transformers.AutoConfig.from_pretrained(path)
    config.id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
    config.label2id = {v: k for k, v in config.id2label.items()}
    config.save_pretrained(path)
    with pytest.raises(ProviderUnavailable) as caught:
        provider.SentimentModel(SPEC, path)
    assert caught.value.code == "model_labels_unsupported"
