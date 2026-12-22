"""The GLiNER entity provider and its use in redaction and the entities stage.

The offline suite never loads a real model: a fake with the provider's
interface stands in for it. tests/integration/test_entity_models.py runs the
real models.
"""

import io
import json
import logging
import re
import sys

import pytest

from nlp_ta.observability import configure_logging
from nlp_ta.pipeline import analyze_text
from nlp_ta.providers import entities as provider
from nlp_ta.stages import Stage, StageStatus

# --- word splitting --------------------------------------------------------


def _words(text):
    return [text[s:e] for _, s, e in provider.WordSplitter()(text)]


def test_cjk_text_splits_into_characters():
    assert _words("田中太郎です") == ["田", "中", "太", "郎", "で", "す"]
    assert _words("我叫张伟。") == ["我", "叫", "张", "伟", "。"]


def test_devanagari_vowel_signs_stay_inside_their_word():
    assert _words("प्रिया शर्मा") == ["प्रिया", "शर्मा"]


def test_other_scripts_split_on_words_and_punctuation():
    assert _words("Rua Augusta 120, Lisboa") == ["Rua", "Augusta", "120", ",", "Lisboa"]
    assert _words("ул. Ленина, д. 15") == ["ул", ".", "Ленина", ",", "д", ".", "15"]


def test_splitter_offsets_index_the_text():
    text = "Calle Mayor 12, 東京都 प्रिया!"
    for word, start, end in provider.WordSplitter()(text):
        assert text[start:end] == word


# --- long texts are read in overlapping windows ----------------------------


def test_windows_cover_every_word_and_overlap():
    text = " ".join(f"w{i}" for i in range(500))
    windows = provider.windows(text, size=200, overlap=50)
    assert windows[0][0] == 0 and windows[-1][1] == len(text)
    for (_, end), (start, _) in zip(windows, windows[1:], strict=False):
        assert start < end  # consecutive windows overlap
    assert all(len(text[s:e].split()) <= 200 for s, e in windows)


def test_short_text_is_one_window():
    assert provider.windows("one two three") == [(0, 13)]


# --- loading ---------------------------------------------------------------


def test_loading_without_the_models_extra_names_the_fix(monkeypatch):
    monkeypatch.setitem(sys.modules, "gliner", None)
    provider.load_entity_models.cache_clear()
    with pytest.raises(provider.ProviderUnavailable) as caught:
        provider.load_entity_models()
    assert caught.value.code == "models_extra_missing"
    provider.load_entity_models.cache_clear()


def test_loading_without_the_models_names_the_fetch_command():
    pytest.importorskip("gliner")
    provider.load_entity_models.cache_clear()
    with pytest.raises(provider.ProviderUnavailable) as caught:
        provider.load_entity_models()
    assert caught.value.code == "model_not_downloaded"
    assert "nlp-ta models fetch entities-pii entities-general entities-backbone-config" in (
        caught.value.message
    )


# --- personal pronouns are not names --------------------------------------

from nlp_ta.pronouns import PRONOUNS, is_pronoun  # noqa: E402


@pytest.mark.parametrize(
    ("value", "language"),
    [
        ("I", "en"),
        ("me", "en"),
        ("Ich", "de"),
        ("Yo", "es"),
        ("私", "ja"),
        ("我", "zh"),
        ("Я", "ru"),
        ("أنا", "ar"),
        ("मैं", "hi"),
        ("I.", "en"),
        ("personne", "fr"),
        ("ninguém", "pt"),
        ("никто", "ru"),
        ("أحد", "ar"),
        ("Io", "it"),
        ("Eu", "pt"),
    ],
)
def test_personal_pronouns_are_recognised(value, language):
    assert is_pronoun(value, language)


@pytest.mark.parametrize(
    ("value", "language"),
    [
        ("Will", "en"),
        ("May", "en"),
        ("Don", "en"),
        ("Mia", "it"),
        ("Ernst", "de"),
        ("Ella", "es"),
        ("Ela", "pt"),
        ("I am", "en"),
        ("Sam", "en"),
        ("私たち田中", "ja"),
    ],
)
def test_given_names_and_longer_spans_are_not_pronouns(value, language):
    assert not is_pronoun(value, language)


@pytest.mark.parametrize(
    ("value", "language"),
    [
        # Elided pronouns: the span stops at the apostrophe ("J'habite").
        ("J", "fr"),
        ("m", "fr"),
        ("M", "it"),
        # First-person possessives.
        ("my", "en"),
        ("Our", "en"),
        ("mon", "fr"),
        ("Ma", "fr"),
        ("nos", "fr"),
        ("Meine", "de"),
        ("meinem", "de"),
        ("unser", "de"),
        ("Mi", "es"),
        ("nuestra", "es"),
        ("Minha", "pt"),
        ("nosso", "pt"),
        ("Mio", "it"),
        ("nostri", "it"),
        ("私の", "ja"),
        ("我が家", "ja"),
        ("我家", "zh"),
        ("我的", "zh"),
        ("我们的", "zh"),
        ("Мой", "ru"),
        ("нашу", "ru"),
        ("لي", "ar"),
        ("मेरा", "hi"),
        ("हमारे", "hi"),
    ],
)
def test_elided_pronouns_and_first_person_possessives_are_recognised(value, language):
    assert is_pronoun(value, language)


@pytest.mark.parametrize(("value", "language"), [("Mía", "es"), ("Mia", "it"), ("Vivo", "es")])
def test_possessives_that_are_given_names_and_verbs_stay_names(value, language):
    assert not is_pronoun(value, language)


def test_every_tier_1_language_has_a_pronoun_list_without_common_given_names():
    assert set(PRONOUNS) == {"en", "es", "fr", "de", "pt", "it", "ja", "zh", "ru", "ar", "hi"}
    given_names = {
        "will",
        "may",
        "don",
        "mia",
        "mía",
        "ella",
        "ela",
        "ernst",
        "mark",
        "sue",
        "said",
    }
    for words in PRONOUNS.values():
        assert not words & given_names


def test_a_pronoun_from_another_language_is_not_filtered():
    assert not is_pronoun("Yo", "en")  # only the detected language's list applies


# --- the pipeline with a fake model ----------------------------------------


class FakeModels:
    """Finds the listed strings, as the real models would, with fixed scores."""

    revision = "fake"

    def __init__(self, found):
        self.found = found  # {label: [(text, score), ...]}
        self.calls = []

    def find(self, text, labels, threshold, *, general_only=False):
        self.calls.append((tuple(labels), threshold, general_only))
        out = []
        for label in labels:
            for value, score in self.found.get(label, []):
                for match in re.finditer(re.escape(value), text):
                    if score >= threshold:
                        out.append(provider.Detection(match.start(), match.end(), label, score))
        return out


CALL = (
    "Agent: Thank you for calling, this is Sarah Mitchell.\n"
    "Customer: Hi Sarah Mitchell, I'm David Okafor and I live at 42 Elm Street, "
    "Springfield, IL 62704. I bought it at Vodafone.\n"
    "Sarah Mitchell: Thank you, David Okafor.\n"
)
FOUND = {
    "person": [("Sarah Mitchell", 0.9), ("David Okafor", 0.35)],
    "address": [("42 Elm Street", 0.8), ("Springfield, IL 62704", 0.4)],
    "organization": [("Vodafone", 0.9)],
}


@pytest.fixture
def fake(monkeypatch):
    models = FakeModels(FOUND)
    monkeypatch.setattr(provider, "load_entity_models", lambda: models)
    return models


def _run(text=CALL, language="en"):
    return analyze_text(text, source_format="txt", language=language)


def test_names_and_addresses_are_redacted_with_numbered_placeholders(fake):
    result = _run()
    texts = [s.text for s in result.transcript.segments]
    joined = " ".join(texts)
    for value in ("Sarah Mitchell", "David Okafor", "42 Elm Street", "Springfield", "62704"):
        assert value not in joined
    assert texts[0] == "Thank you for calling, this is [NAME 1]."
    # The two address pieces are joined into one placeholder.
    assert "I live at [ADDRESS 1]." in texts[1]
    # Four in the text, plus the speaker label (counted once per label, as
    # speaker labels with identifiers already are).
    assert result.redaction.counts["name"] == 5
    assert result.redaction.counts["address"] == 1


def test_redaction_uses_threshold_0_3(fake):
    _run()
    redaction_calls = [c for c in fake.calls if "person" in c[0]]
    assert redaction_calls and all(c[1] == pytest.approx(0.3) for c in redaction_calls)


def test_a_speaker_label_that_is_a_detected_name_shares_its_placeholder(fake):
    result = _run()
    assert result.transcript.segments[2].speaker == "[NAME 1]"
    assert "Sarah Mitchell" not in {s.speaker for s in result.speakers}


def test_entities_point_into_the_redacted_text(fake):
    result = _run()
    assert result.stage_status[Stage.ENTITIES] is StageStatus.COMPLETED
    labels = {(e.label, e.text) for e in result.entities}
    assert ("PERSON", "[NAME 1]") in labels
    assert ("ADDRESS", "[ADDRESS 1]") in labels
    assert ("ORGANIZATION", "Vodafone") in labels
    # AnalysisResult itself checks that every span matches its segment text.
    for entity in result.entities:
        segment = result.transcript.segments[entity.segment_index]
        assert segment.text[entity.start_char : entity.end_char] == entity.text


def test_entity_spans_never_cover_part_of_a_placeholder(monkeypatch):
    models = FakeModels({**FOUND, "location": [("NAME", 0.9)]})
    monkeypatch.setattr(provider, "load_entity_models", lambda: models)
    result = _run()
    assert not [e for e in result.entities if e.label == "LOCATION"]


def test_names_not_redacted_warning_only_without_the_models(fake):
    assert "names_not_redacted" not in {w.code for w in _run().warnings}


def test_without_the_models_names_are_left_and_the_warning_says_so(monkeypatch):
    def unavailable():
        raise provider.ProviderUnavailable("model_not_downloaded", "Run: nlp-ta models fetch")

    monkeypatch.setattr(provider, "load_entity_models", unavailable)
    result = _run()
    codes = {(w.code, w.stage) for w in result.warnings}
    assert ("names_not_redacted", Stage.REDACT) in codes
    assert result.stage_status[Stage.ENTITIES] is StageStatus.SKIPPED
    assert "Sarah Mitchell" in result.transcript.segments[0].text


def test_a_model_error_during_redaction_keeps_the_result_and_warns(monkeypatch):
    class Broken(FakeModels):
        def find(self, *args, **kwargs):
            raise RuntimeError("Sarah Mitchell")  # message must not reach the result

    monkeypatch.setattr(provider, "load_entity_models", lambda: Broken({}))
    result = _run()
    warning = next(w for w in result.warnings if w.code == "names_not_redacted")
    assert "RuntimeError" in warning.message and "Sarah" not in warning.message


@pytest.mark.parametrize(
    ("language", "warned"),
    [("en", False), ("fr", False), ("hi", False), ("es", True), ("ja", True), ("nl", True)],
)
def test_addresses_warning_for_languages_not_measured_as_reliable(fake, language, warned):
    codes = {w.code for w in _run(language=language).warnings}
    assert ("addresses_unreliable" in codes) is warned


def test_cjk_addresses_are_redacted_by_pattern_even_if_the_model_misses_them(monkeypatch):
    models = FakeModels({})
    monkeypatch.setattr(provider, "load_entity_models", lambda: models)
    result = _run("住所は愛知県名古屋市中村区名駅1丁目1番4号です。", language="ja")
    assert result.transcript.segments[0].text == "住所は[ADDRESS 1]です。"


@pytest.mark.parametrize(
    ("text", "language", "kept", "redacted"),
    [
        (
            "Customer: I think Will and May called. I'm Don.",
            "en",
            ["I think", "I'm"],
            ["Will", "May", "Don"],
        ),
        ("Kunde: Ich bin Ernst.", "de", ["Ich bin"], ["Ernst"]),
        ("Cliente: Yo soy Mia.", "es", ["Yo soy"], ["Mia"]),
        ("お客様: 私は田中です。", "ja", ["私は"], ["田中"]),
    ],
)
def test_pronouns_tagged_as_names_stay_but_one_word_names_are_redacted(
    monkeypatch, text, language, kept, redacted
):
    # The fake matches substrings, so each language gets only its own words
    # (otherwise "I" would match inside "Ich").
    people = {
        "en": ["I", "Will", "May", "Don"],
        "de": ["Ich", "Ernst"],
        "es": ["Yo", "Mia"],
        "ja": ["私", "田中"],
    }[language]
    models = FakeModels({"person": [(p, 0.9) for p in people]})
    monkeypatch.setattr(provider, "load_entity_models", lambda: models)
    out = analyze_text(text, source_format="txt", language=language).transcript.segments[0].text
    assert all(value in out for value in kept), out
    assert not [value for value in redacted if value in out], out


@pytest.mark.parametrize(
    ("text", "language", "person", "address", "expected"),
    [
        (
            "J'habite au 12 rue de la Paix.",
            "fr",
            "J",
            "12 rue de la Paix",
            "J'habite au [ADDRESS 1].",
        ),
        (
            "Meine Adresse ist Am Markt 7.",
            "de",
            "Meine",
            "Am Markt 7",
            "Meine Adresse ist [ADDRESS 1].",
        ),
        ("我家在朝阳区望京街10号。", "zh", "我家", "朝阳区望京街10号", "我家在[ADDRESS 1]。"),
        # "Vivo" (I live) is tagged as a name and stays hidden (decision 0003).
        ("Vivo en la Calle Mayor 3.", "es", "Vivo", "Calle Mayor 3", "[NAME 1] en la [ADDRESS 1]."),
    ],
)
def test_reported_words_redacted_as_names(monkeypatch, text, language, person, address, expected):
    # The spans the real models return for these sentences.
    models = FakeModels({"person": [(person, 0.75)], "address": [(address, 0.9)]})
    monkeypatch.setattr(provider, "load_entity_models", lambda: models)
    result = analyze_text(text, source_format="txt", language=language)
    assert result.transcript.segments[0].text == expected


def test_pronoun_spans_are_not_filtered_as_addresses(monkeypatch):
    models = FakeModels({"address": [("home", 0.9)]})
    monkeypatch.setattr(provider, "load_entity_models", lambda: models)
    out = _run("Customer: I work from home.").transcript.segments[0].text
    assert out == "I work from [ADDRESS 1]."  # accepted over-redaction (decision 0003)


def test_logs_hold_no_names_or_addresses(fake):
    stream = io.StringIO()
    handler = configure_logging("DEBUG", stream)
    try:
        _run()
    finally:
        logging.getLogger("nlp_ta").removeHandler(handler)
    output = stream.getvalue()
    assert [json.loads(line) for line in output.splitlines()]
    for value in ("Sarah", "Mitchell", "Okafor", "Elm Street", "62704", "Vodafone"):
        assert value not in output
