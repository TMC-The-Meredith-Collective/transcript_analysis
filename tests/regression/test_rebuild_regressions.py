"""The correct behaviour for each defect reproduced in the review.

Each case started as a strict expected failure and lost its marker when the
Build phase implemented it; the build criterion `regression-cases` requires
no markers left. The sentiment case needs the real model, so it carries the
integration marker and runs where the model is downloaded.

The calls below are the Build phase's API contract:

- nlp_ta.text.normalise(text, language) -> str
- nlp_ta.text.split_sentences(text, language) -> list[str]
- nlp_ta.ingest.parse_text(content, source_format, source_name)
    -> tuple[Transcript, list[AnalysisWarning]]
- nlp_ta.analysis.keyphrases(text, language) -> list[Keyphrase]
- nlp_ta.analysis.sentiment(text, language) -> SentimentScore
- nlp_ta.domain.telecom_mentions(text, language) -> list[DomainMention]
"""

import importlib

import cases
import pytest

from nlp_ta.schema import SentimentLabel, SourceFormat

build = pytest.mark.xfail(strict=True, reason="Build phase: not implemented yet")


def _call(module, function, *args):
    return getattr(importlib.import_module(f"nlp_ta.{module}"), function)(*args)


def _parse(content, source_format, name):
    if isinstance(content, bytes):
        content = content.decode("utf-8")
    return _call("ingest", "parse_text", content, source_format, name)


# Finding 5
def test_normalise_keeps_content_words():
    assert "like" in _call("text", "normalise", cases.CLEAN_CONTENT_WORD, "en").split()


def test_normalise_keeps_clock_times():
    assert "5:00" in _call("text", "normalise", cases.CLEAN_CLOCK_TIMES, "en")


def test_normalise_keeps_line_openers():
    assert _call("text", "normalise", cases.CLEAN_LINE_OPENER, "en").startswith("Note:")


# Finding 4
def test_japanese_sentences_are_split():
    assert _call("text", "split_sentences", cases.JAPANESE_FOUR_SENTENCES, "ja") == [
        "インターネットが繋がりません。",
        "昨日から使えません。",
        "料金を返してください。",
        "とても困っています。",
    ]


# Finding 6
def test_non_ascii_speakers_are_detected():
    transcript, _ = _parse(cases.TXT_NON_ASCII_SPEAKERS, SourceFormat.TXT, "call.txt")
    assert transcript.speakers() == ("Agent", "José", "田中")


def test_colon_lines_are_not_speakers():
    transcript, _ = _parse(cases.TXT_FALSE_SPEAKERS, SourceFormat.TXT, "call.txt")
    assert transcript.speakers() == ("Agent",)
    assert "Note: the time was 10:30" in transcript.full_text()


# Finding 7
def test_vtt_timestamps_and_voice_tags():
    transcript, _ = _parse(cases.VTT_HOUR_TIMESTAMPS_AND_VOICE_TAG, SourceFormat.VTT, "call.vtt")
    first, second = transcript.segments
    assert (first.speaker, first.text, first.start_seconds, first.end_seconds) == (
        "Agent",
        "Hello there",
        1.0,
        4.0,
    )
    assert (second.text, second.start_seconds) == ("Second cue", 5.0)


def test_srt_with_crlf_keeps_every_cue():
    transcript, _ = _parse(cases.SRT_CRLF, SourceFormat.SRT, "call.srt")
    assert [s.text for s in transcript.segments] == ["Hello", "World"]


def test_short_csv_row_is_skipped_with_a_warning():
    transcript, warnings = _parse(cases.CSV_WITH_SHORT_ROW, SourceFormat.CSV, "call.csv")
    assert [s.text for s in transcript.segments] == ["Hello", "Goodbye"]
    assert [w.code for w in warnings] == ["row_skipped"]


# Finding 13
def test_spanish_keyphrases_exclude_stopwords():
    phrases = [
        k.text.lower() for k in _call("analysis", "keyphrases", cases.SPANISH_COMPLAINT, "es")
    ]
    assert phrases
    # Check every word of every phrase: "la factura" must fail as well as "la".
    words = {word for phrase in phrases for word in phrase.split()}
    assert not words & cases.SPANISH_STOPWORDS


def test_generic_words_are_not_telecom_terms():
    assert _call("domain", "telecom_mentions", cases.NON_TELECOM_SENTENCE, "en") == []


# Finding 3: needs the real multilingual sentiment model, so it runs with the
# integration marker where the model is downloaded (nlp-ta models fetch).
@pytest.mark.integration
@pytest.mark.parametrize(
    ("text", "language"), [(cases.GERMAN_NEGATIVE, "de"), (cases.JAPANESE_NEGATIVE, "ja")]
)
def test_negative_non_english_text_scores_negative(text, language):
    assert _call("analysis", "sentiment", text, language).label is SentimentLabel.NEGATIVE
