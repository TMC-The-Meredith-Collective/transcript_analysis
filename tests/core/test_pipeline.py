"""End-to-end analysis of text transcripts with the offline providers."""

import io
import json
import logging
from datetime import UTC, datetime

import pytest

from nlp_ta.errors import InputError
from nlp_ta.languages import LanguageTier
from nlp_ta.observability import JsonFormatter, configure_logging
from nlp_ta.pipeline import analyze_file, analyze_text
from nlp_ta.schema import AnalysisResult, SourceFormat
from nlp_ta.stages import Stage, StageStatus

CALL = (
    "Agent: Thank you for calling, how can I help?\n"
    "Customer: My internet has been down since Monday and the router shows a red light.\n"
    "Customer: You can reach me on +1 202-555-0143 or jane.doe@example.com.\n"
    "Agent: I see an outage in your area. I will add a credit to your bill.\n"
    "Customer: Thanks. If it happens again I will cancel my contract.\n"
)
PII_VALUES = ("+1 202-555-0143", "jane.doe@example.com")
FIXED_TIME = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _analyse(content=CALL, **options):
    options.setdefault("source_format", SourceFormat.TXT)
    options.setdefault("source_name", "call.txt")
    options.setdefault("clock", lambda: FIXED_TIME)
    return analyze_text(content, **options)


def test_english_call_produces_a_valid_redacted_result():
    result = _analyse()
    # Round-trips through the public contract.
    assert AnalysisResult.model_validate_json(result.model_dump_json()) == result
    assert result.language.language == "en" and result.language.tier is LanguageTier.FULL
    dumped = result.model_dump_json()
    assert not any(value in dumped for value in PII_VALUES)
    assert dict(result.redaction.counts) == {"phone": 1, "email": 1}
    assert [s.speaker for s in result.speakers] == ["Agent", "Customer"]
    assert {m.term for m in result.domain_mentions} >= {"internet", "router", "outage", "bill"}
    assert result.keyphrases and result.summary.sentences


def test_stage_statuses_for_offline_text_analysis():
    status = _analyse().stage_status
    completed = {
        Stage.INGEST,
        Stage.LANGUAGE_ID,
        Stage.REDACT,
        Stage.SEGMENT,
        Stage.KEYPHRASES,
        Stage.SUMMARY,
        Stage.DOMAIN,
        Stage.REPORT,
    }
    assert {s for s, v in status.items() if v is StageStatus.COMPLETED} == completed
    assert {s for s, v in status.items() if v is StageStatus.NOT_APPLICABLE} == {
        Stage.TRANSCRIBE,
        Stage.DIARIZE,
    }
    assert {s for s, v in status.items() if v is StageStatus.SKIPPED} == {
        Stage.SENTIMENT,
        Stage.ENTITIES,
        Stage.TOPICS,
    }


def test_skipped_model_stages_explain_themselves():
    result = _analyse()
    codes = {(w.stage, w.code) for w in result.warnings}
    assert {
        (Stage.ENTITIES, "provider_unavailable"),
        (Stage.TOPICS, "provider_unavailable"),
    } <= codes
    # Sentiment names the missing piece: the model extra or the model files.
    sentiment_codes = {code for stage, code in codes if stage is Stage.SENTIMENT}
    assert sentiment_codes & {"models_extra_missing", "model_not_downloaded"}
    assert result.sentiment is None and result.entities == () and result.topics == ()


def test_every_completed_stage_has_provenance():
    result = _analyse()
    completed = {s for s, v in result.stage_status.items() if v is StageStatus.COMPLETED}
    assert {p.stage for p in result.provenance} == completed
    language = next(p for p in result.provenance if p.stage is Stage.LANGUAGE_ID)
    assert language.provider.startswith("py3langid ")


def test_language_without_a_lexicon_skips_only_the_domain_stage():
    result = _analyse("Agent: こんにちは、昨日からインターネットが繋がりません。\n")
    assert result.language.language == "ja"
    assert result.stage_status[Stage.DOMAIN] is StageStatus.SKIPPED
    assert result.stage_status[Stage.KEYPHRASES] is StageStatus.COMPLETED
    assert ("no_lexicon", Stage.DOMAIN) in {(w.code, w.stage) for w in result.warnings}


def test_partial_tier_language_runs_text_stages_only():
    result = _analyse("Hallo, mijn internet werkt al sinds gisteren niet meer. Ik wil opzeggen.")
    assert result.language.tier is LanguageTier.PARTIAL
    assert result.stage_status[Stage.KEYPHRASES] is StageStatus.COMPLETED
    assert result.stage_status[Stage.SUMMARY] is StageStatus.COMPLETED
    for stage in (Stage.SENTIMENT, Stage.ENTITIES, Stage.DOMAIN):
        assert result.stage_status[stage] is StageStatus.SKIPPED
    assert ("language_not_supported", Stage.DOMAIN) in {(w.code, w.stage) for w in result.warnings}


def test_undetermined_language_still_redacts_and_reports():
    result = _analyse("ok +1 202-555-0143")
    assert result.language.language == "und"
    assert result.language.tier is LanguageTier.UNSUPPORTED
    assert "+1 202-555-0143" not in result.transcript.full_text()
    assert result.stage_status[Stage.REDACT] is StageStatus.COMPLETED
    assert ("language_uncertain", Stage.LANGUAGE_ID) in {(w.code, w.stage) for w in result.warnings}


def test_caller_language_overrides_detection():
    result = _analyse("ok", language="es")
    assert (result.language.language, result.language.detector) == ("es", "caller")


def test_ingest_warnings_reach_the_result():
    result = _analyse("speaker,text\nAgent,Hello there\nbroken row\n", source_format="csv")
    assert ("row_skipped", Stage.INGEST) in {(w.code, w.stage) for w in result.warnings}


def test_speaker_identifiers_are_redacted_and_kept_distinct():
    # Conference bridges label dial-in speakers with their numbers.
    content = "speaker,text\n+1 202-555-0143,Hello\n+44 20 7946 0958,Hi\nAgent,Welcome\n"
    result = _analyse(content, source_format="csv")
    assert [s.speaker for s in result.speakers] == ["[PHONE 1]", "[PHONE 2]", "Agent"]


def test_summary_length_is_validated():
    with pytest.raises(InputError) as caught:
        _analyse(summary_sentences=11)
    assert caught.value.code == "invalid_summary_sentences"
    assert len(_analyse(summary_sentences=1).summary.sentences) == 1


def test_a_failing_optional_stage_is_reported_not_raised(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("secret transcript text")

    monkeypatch.setattr("nlp_ta.analysis.keyphrases", broken)
    result = _analyse()
    assert result.stage_status[Stage.KEYPHRASES] is StageStatus.FAILED
    warning = next(w for w in result.warnings if w.stage is Stage.KEYPHRASES)
    assert warning.code == "stage_failed" and "secret" not in warning.message


def test_determinism_same_input_same_result_apart_from_ids_times_and_durations():
    def stable(result):
        data = result.model_dump(mode="json", exclude={"trace_id", "created_at"})
        for entry in data["provenance"]:
            entry.pop("duration_ms")
        return data

    first = _analyse(clock=lambda: datetime.now(UTC))
    second = _analyse(clock=lambda: datetime.now(UTC))
    assert first.trace_id != second.trace_id
    assert stable(first) == stable(second)


def test_logs_are_json_with_trace_ids_and_no_personal_data():
    stream = io.StringIO()
    handler = configure_logging("DEBUG", stream)
    try:
        result = _analyse()
        with pytest.raises(InputError):
            _analyse("\n")
    finally:
        logging.getLogger("nlp_ta").removeHandler(handler)
    output = stream.getvalue()
    records = [json.loads(line) for line in output.splitlines()]
    assert records, "the run logged nothing"
    assert {r["event"] for r in records} >= {
        "analysis_started",
        "stage_completed",
        "analysis_completed",
    }
    assert all(r["trace_id"] == result.trace_id for r in records if r.get("stage") == "redact")
    sensitive = [*PII_VALUES, "router shows a red light", "Customer", "Thank you for calling"]
    assert not [value for value in sensitive if value in output]


def test_log_formatter_drops_arguments_and_exception_messages():
    record = logging.LogRecord(
        "nlp_ta", logging.ERROR, __file__, 1, "event_name %s", ("secret",), None
    )
    try:
        raise ValueError("secret value")
    except ValueError:
        import sys

        record.exc_info = sys.exc_info()
    line = JsonFormatter().format(record)
    assert "secret" not in line
    assert json.loads(line)["error_type"] == "ValueError"


def test_analyze_file_reads_decodes_and_names_the_source(tmp_path):
    path = tmp_path / "call.vtt"
    path.write_bytes(
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n<v Agent>Your bill is ready.</v>\n".encode(
            "utf-16"
        )
    )
    result = analyze_file(path, language="en")
    assert result.transcript.source_name == "call.vtt"
    assert result.transcript.source_format is SourceFormat.VTT
    assert result.speakers[0].talk_time_seconds == 2.0


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("missing.txt", "file_not_found"),
        ("call.wav", "unsupported_format"),
        ("call.docx", "unsupported_format"),
    ],
)
def test_analyze_file_rejects_what_it_cannot_read(tmp_path, name, code):
    path = tmp_path / name
    if name != "missing.txt":
        path.write_bytes(b"data")
    with pytest.raises(InputError) as caught:
        analyze_file(path)
    assert caught.value.code == code


def test_analyze_file_enforces_the_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("nlp_ta.pipeline.MAX_TEXT_FILE_BYTES", 4)
    path = tmp_path / "call.txt"
    path.write_text("Agent: hello", encoding="utf-8")
    with pytest.raises(InputError) as caught:
        analyze_file(path)
    assert caught.value.code == "file_too_large"


def test_language_without_phone_regions_warns_on_the_redact_stage():
    result = _analyse("ok +1 202-555-0143")
    warning = next(w for w in result.warnings if w.code == "phone_regions_unknown")
    assert warning.stage is Stage.REDACT
    known = _analyse()
    assert "phone_regions_unknown" not in {w.code for w in known.warnings}


def test_every_result_says_names_are_not_redacted_yet():
    result = _analyse()
    assert ("names_not_redacted", Stage.REDACT) in {(w.code, w.stage) for w in result.warnings}


def test_invalid_caller_language_is_an_input_error():
    with pytest.raises(InputError) as caught:
        _analyse(language="!!")
    assert caught.value.code == "invalid_language"


def test_speaker_stats_ignore_placeholders_and_merge_overlapping_cues():
    content = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:04.000\n<v Agent>Call +1 202-555-0143 now</v>\n\n"
        "00:00:02.000 --> 00:00:06.000\n<v Agent>Still talking</v>\n"
    )
    result = _analyse(content, source_format="vtt", language="en")
    (agent,) = result.speakers
    assert agent.word_count == 4
    assert agent.talk_time_seconds == 6.0


def test_literal_placeholder_speakers_stay_distinct_from_redacted_ones():
    content = "speaker,text\n[PHONE 1],Hello\n+1 202-555-0143,Hi\n"
    result = _analyse(content, source_format="csv")
    assert [s.speaker for s in result.speakers] == ["[PHONE 1]", "[PHONE 2]"]


def test_directories_and_unreadable_paths_are_input_errors(tmp_path):
    folder = tmp_path / "folder.txt"
    folder.mkdir()
    with pytest.raises(InputError) as caught:
        analyze_file(folder)
    assert caught.value.code == "not_a_file"


def test_files_are_read_with_a_hard_size_bound(tmp_path, monkeypatch):
    path = tmp_path / "call.txt"
    path.write_text("Agent: hello there", encoding="utf-8")
    # stat() reports a small size, as if the file grew after the check.
    monkeypatch.setattr("nlp_ta.pipeline.MAX_TEXT_FILE_BYTES", 8)
    real_stat = type(path).stat

    def small_stat(self, *args, **kwargs):
        result = real_stat(self, *args, **kwargs)
        return type("Stat", (), {"st_size": 1, "st_mode": result.st_mode})()

    monkeypatch.setattr(type(path), "stat", small_stat)
    with pytest.raises(InputError) as caught:
        analyze_file(path)
    assert caught.value.code == "file_too_large"
