"""Integration: the real pinned GLiNER models (decision 0003).

Run where the models are downloaded:
    nlp-ta models fetch entities-pii entities-general entities-backbone-config
These sentences are new, not the probe set the threshold was chosen on.
Quality per language is measured in the evaluation phase, not here.
"""

import io
import logging
from pathlib import Path

import pytest

from nlp_ta import models
from nlp_ta.observability import configure_logging
from nlp_ta.pipeline import analyze_file, analyze_text
from nlp_ta.providers.entities import BACKBONE, GENERAL_MODEL, PII_MODEL
from nlp_ta.stages import Stage, StageStatus

pytestmark = pytest.mark.integration
SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def test_the_pinned_entity_models_are_downloaded():
    for name in (PII_MODEL, GENERAL_MODEL, BACKBONE):
        assert models.is_present(models.REGISTRY[name]), f"Run: nlp-ta models fetch {name}"


@pytest.mark.parametrize(
    ("text", "language", "private"),
    [
        (
            "Customer: My name is Oliver Grant and I live at 5 Mill Lane, Oxford OX1 2JD.",
            "en",
            ["Oliver", "Grant", "Mill Lane", "OX1"],
        ),
        (
            "Kunde: Ich bin Katrin Vogel und wohne in der Lindenstraße 8, 04109 Leipzig.",
            "de",
            ["Katrin", "Vogel", "Lindenstraße", "04109"],
        ),
        ("Cliente: Me llamo Rosa Delgado.", "es", ["Rosa", "Delgado"]),
        ("Клиент: Меня зовут Игорь Лебедев.", "ru", ["Игорь", "Лебедев"]),
        ("العميل: اسمي هالة يوسف.", "ar", ["هالة", "يوسف"]),
        ("ग्राहक: मेरा नाम अर्जुन मल्होत्रा है।", "hi", ["अर्जुन", "मल्होत्रा"]),
        (
            "お客様: 中村健二です。住所は宮城県仙台市青葉区国分町3丁目6番1号です。",
            "ja",
            ["中村", "健二", "仙台", "国分町"],
        ),
        (
            "客户: 我叫周杰,住在湖南省长沙市岳麓区麓山南路932号。",
            "zh",
            ["周杰", "长沙", "麓山南路"],
        ),
    ],
)
def test_names_and_addresses_are_hidden(text, language, private):
    result = analyze_text(text, source_format="txt", language=language)
    redacted = " ".join(s.text for s in result.transcript.segments)
    assert [value for value in private if value in redacted] == []
    assert result.redaction.counts.get("name", 0) >= 1
    assert "names_not_redacted" not in {w.code for w in result.warnings}


def test_sample_calls_complete_the_entities_stage():
    spec = models.REGISTRY[GENERAL_MODEL]
    for name in ("call_en.txt", "llamada_es.vtt"):
        result = analyze_file(SAMPLES / name)
        assert result.stage_status[Stage.ENTITIES] is StageStatus.COMPLETED, name
        entry = next(p for p in result.provenance if p.stage is Stage.ENTITIES)
        assert entry.model_revision == spec.revision
        for entity in result.entities:
            segment = result.transcript.segments[entity.segment_index]
            assert segment.text[entity.start_char : entity.end_char] == entity.text


def test_a_real_run_logs_no_personal_data():
    stream = io.StringIO()
    handler = configure_logging("DEBUG", stream)
    try:
        analyze_text(
            "Customer: I'm Oliver Grant, 5 Mill Lane, Oxford OX1 2JD.",
            source_format="txt",
            language="en",
        )
    finally:
        logging.getLogger("nlp_ta").removeHandler(handler)
    output = stream.getvalue()
    assert output
    assert [v for v in ("Oliver", "Grant", "Mill Lane", "OX1") if v in output] == []
