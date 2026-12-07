"""The nlp-ta command line."""

import json
import logging

import pytest

from nlp_ta.cli import EXIT_INPUT, EXIT_INTERNAL, EXIT_OK, EXIT_USAGE, main
from nlp_ta.schema import AnalysisResult


@pytest.fixture(autouse=True)
def _restore_logging():
    logger = logging.getLogger("nlp_ta")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture
def call(tmp_path):
    path = tmp_path / "call.txt"
    path.write_text(
        "Agent: Hello, how can I help?\nCustomer: My router is broken, call +1 202-555-0143.\n",
        encoding="utf-8",
    )
    return path


def test_analyze_prints_a_valid_result(call, capsys):
    assert main(["analyze", str(call), "--summary-sentences", "1"]) == EXIT_OK
    out = capsys.readouterr().out
    result = AnalysisResult.model_validate_json(out)
    assert result.transcript.source_name == "call.txt"
    assert "+1 202-555-0143" not in out


def test_analyze_writes_to_a_file(call, tmp_path, capsys):
    target = tmp_path / "result.json"
    assert main(["analyze", str(call), "--output", str(target)]) == EXIT_OK
    assert capsys.readouterr().out == ""
    AnalysisResult.model_validate_json(target.read_text(encoding="utf-8"))


def test_input_errors_are_json_on_stderr(tmp_path, capsys):
    assert main(["analyze", str(tmp_path / "missing.txt")]) == EXIT_INPUT
    error = json.loads(capsys.readouterr().err.splitlines()[-1])["error"]
    assert error["code"] == "file_not_found"


def test_usage_errors_exit_2(call, capsys):
    assert main(["analyze", str(call), "--summary-sentences", "11"]) == EXIT_USAGE
    assert main([]) == EXIT_USAGE


def test_unexpected_errors_report_the_type_only(call, capsys, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("secret transcript text")

    monkeypatch.setattr("nlp_ta.cli.analyze_file", broken)
    assert main(["analyze", str(call)]) == EXIT_INTERNAL
    err = capsys.readouterr().err
    assert "secret" not in err
    assert json.loads(err.splitlines()[-1])["error"]["code"] == "internal_error"


def test_schema_command_prints_the_contract(capsys):
    assert main(["schema"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["title"] == "AnalysisResult"


def test_version(capsys):
    assert main(["--version"]) == EXIT_OK
    assert "nlp-ta 0.1.0" in capsys.readouterr().out


def test_unwritable_output_is_a_structured_error(call, tmp_path, capsys):
    target = tmp_path / "missing-dir" / "result.json"
    assert main(["analyze", str(call), "--output", str(target)]) == EXIT_INPUT
    error = json.loads(capsys.readouterr().err.splitlines()[-1])["error"]
    assert error["code"] == "output_failed"
    assert not list(tmp_path.glob("**/*.tmp"))


def test_unknown_log_level_is_a_usage_error(call, tmp_path):
    assert main(["analyze", str(call), "--log-level", "verbose"]) == EXIT_USAGE
    target = str(tmp_path / "out.json")
    assert main(["analyze", str(call), "--log-level", "debug", "--output", target]) == EXIT_OK


def test_usage_errors_are_json_on_stderr(call, capsys):
    assert main(["analyze", str(call), "--summary-sentences", "0"]) == EXIT_USAGE
    error = json.loads(capsys.readouterr().err.splitlines()[-1])["error"]
    assert error["code"] == "usage" and "summary-sentences" in error["message"]


def test_output_may_not_overwrite_the_input(call, capsys):
    before = call.read_text(encoding="utf-8")
    assert main(["analyze", str(call), "--output", str(call)]) == EXIT_USAGE
    assert (
        json.loads(capsys.readouterr().err.splitlines()[-1])["error"]["code"] == "output_is_input"
    )
    assert call.read_text(encoding="utf-8") == before


def test_schema_write_failure_is_a_structured_error(tmp_path, capsys):
    target = tmp_path / "missing" / "schema.json"
    assert main(["schema", "--write", str(target)]) == EXIT_INPUT
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["error"]["code"] == "output_failed"


def test_invalid_language_is_an_input_error(call, capsys):
    assert main(["analyze", str(call), "--language", "!!"]) == EXIT_INPUT
    assert (
        json.loads(capsys.readouterr().err.splitlines()[-1])["error"]["code"] == "invalid_language"
    )


def test_models_list_shows_pins_without_network(capsys):
    assert main(["models", "list"]) == EXIT_OK
    (entry,) = [m for m in json.loads(capsys.readouterr().out) if m["name"] == "sentiment"]
    assert entry["present"] is False and len(entry["revision"]) == 40


def test_models_fetch_reports_download_failures_as_json(monkeypatch, capsys):
    def offline(spec, **kwargs):
        raise OSError("network is off")

    monkeypatch.setattr("nlp_ta.models.fetch", offline)
    assert main(["models", "fetch", "sentiment"]) == EXIT_INPUT
    error = json.loads(capsys.readouterr().err.splitlines()[-1])["error"]
    assert error["code"] == "fetch_failed" and "network is off" not in error["message"]


def test_models_fetch_rejects_unknown_names(capsys):
    assert main(["models", "fetch", "nonexistent"]) == EXIT_USAGE
