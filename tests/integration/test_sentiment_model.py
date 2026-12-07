"""Integration: the real pinned sentiment model.

Run where the model is downloaded (see the README, "Running the model
checks"). These check that the provider loads the pinned model and gets clear
cases right; per-language quality is measured by the sentiment-macro-f1
evaluation, not here.
"""

from pathlib import Path

import pytest

from nlp_ta import analysis, models
from nlp_ta.pipeline import analyze_file
from nlp_ta.schema import SentimentLabel
from nlp_ta.stages import Stage, StageStatus

pytestmark = pytest.mark.integration
SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def test_the_pinned_model_is_downloaded():
    spec = models.REGISTRY["sentiment"]
    assert models.is_present(spec), "Run: nlp-ta models fetch sentiment"


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("The service is terrible and I am very angry.", "en", SentimentLabel.NEGATIVE),
        ("Thank you so much, the technician was wonderful.", "en", SentimentLabel.POSITIVE),
        ("El servicio es pésimo y estoy muy enfadado.", "es", SentimentLabel.NEGATIVE),
        ("Muchas gracias, todo funciona perfectamente.", "es", SentimentLabel.POSITIVE),
    ],
)
def test_clear_cases(text, language, expected):
    assert analysis.sentiment(text, language).label is expected


def test_sample_calls_complete_the_sentiment_stage():
    for name in ("call_en.txt", "llamada_es.vtt"):
        result = analyze_file(SAMPLES / name)
        assert result.stage_status[Stage.SENTIMENT] is StageStatus.COMPLETED, name
        entry = next(p for p in result.provenance if p.stage is Stage.SENTIMENT)
        assert entry.model_revision == models.REGISTRY["sentiment"].revision
