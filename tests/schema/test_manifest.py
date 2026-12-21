"""The manifest, system prompt and success criteria agree with the package."""

import tomllib
from datetime import date
from pathlib import Path

import yaml

import nlp_ta
from nlp_ta.languages import TIER_1_TARGETS

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = yaml.safe_load((ROOT / "agent.yaml").read_text(encoding="utf-8"))
CRITERIA = yaml.safe_load((ROOT / "evals" / "criteria.yaml").read_text(encoding="utf-8"))[
    "criteria"
]


def test_manifest_identity_matches_package():
    assert MANIFEST["name"] == "nlp_ta"
    assert MANIFEST["version"] == nlp_ta.__version__


def test_manifest_files_exist():
    assert (ROOT / MANIFEST["system_prompt"]).is_file()
    assert (ROOT / MANIFEST["result_schema"]).is_file()


def test_manifest_language_targets_match_policy():
    assert set(MANIFEST["languages"]["tier_1_targets"]) == TIER_1_TARGETS


def test_llm_providers_are_opt_in_and_get_redacted_text_only():
    model = MANIFEST["model"]
    assert model["default_provider"] == "offline-stub"
    assert model["llm_enabled_by_default"] is False
    assert model["llm_input"] == "redacted_text_only"


def test_criteria_are_complete_and_unique():
    ids = [criterion["id"] for criterion in CRITERIA]
    assert len(ids) == len(set(ids))
    for criterion in CRITERIA:
        assert {"id", "phase", "description", "metric", "threshold", "verify"} <= set(criterion)
        assert criterion["phase"] in {"build", "tune", "evaluate"}
        assert criterion["verify"].startswith("uv run ")


def test_model_quality_thresholds_are_confirmed_or_marked_proposed():
    # A quality threshold without either mark would look settled when nobody
    # signed it off.
    for criterion in CRITERIA:
        if criterion["phase"] == "evaluate":
            confirmed = isinstance(criterion.get("confirmed"), date)
            proposed = criterion.get("proposed") is True
            assert confirmed != proposed, criterion["id"]


# Thresholds the owner confirmed on 2026-11-29. Changing one here is a
# decision, not a fix: never lower a value to make an evaluation pass.
CONFIRMED_THRESHOLDS = {
    "language-id-accuracy": 0.95,
    "segmentation-f1": 0.90,
    "sentiment-macro-f1": 0.65,
    "entity-f1": 0.60,
    "asr-error-rate": 0.20,
    "summary-judge": 4.0,
    # Matches the published VoxConverse v0.3 result for pyannote's 3.1 and
    # community-1 pipelines (11.2%), scored the same strict way.
    "diarization-error-rate": 0.112,
}


def test_confirmed_thresholds_are_unchanged():
    confirmed = {
        criterion["id"]: criterion["threshold"]
        for criterion in CRITERIA
        if isinstance(criterion.get("confirmed"), date)
    }
    assert confirmed == CONFIRMED_THRESHOLDS


def test_service_binds_to_localhost_on_the_allocated_port():
    # 8000 is insight-agent and 8001 research_assistant; 8002 is free on the
    # owner's machine and outside the Windows dynamic port range.
    assert MANIFEST["port"] == 8002
    assert MANIFEST["host"] == "127.0.0.1"


def test_manifest_python_range_matches_pyproject():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert MANIFEST["python"] == pyproject["project"]["requires-python"] == ">=3.12,<3.16"


def test_default_providers_exclude_components_without_python_3_15_support():
    # See docs/decisions/0001-python-3-15-stack.md for why each was replaced.
    excluded = {"faster-whisper", "pyannote", "presidio", "lingua", "bertopic", "onnxruntime"}
    assert not excluded & set(MANIFEST["model"]["local_providers"])


def test_invoke_request_supports_retries_and_summary_length():
    request = MANIFEST["invoke"]["request"]
    assert "idempotency_key" in request
    assert "summary_sentences" in request


def _criterion(criterion_id):
    return next(c for c in CRITERIA if c["id"] == criterion_id)


def test_regression_gate_fails_on_remaining_xfails_and_includes_integration_cases():
    verify = _criterion("regression-cases")["verify"]
    assert "--runxfail" in verify
    assert "-m 'not legacy'" in verify


def test_entity_benchmark_is_one_fixed_dataset_and_split():
    description = _criterion("entity-f1")["description"]
    assert "WikiANN" in description and "test split" in description
    assert "MultiCoNER" not in description


def test_diarization_is_scored_strictly_on_a_fixed_dataset():
    # Strict scoring: no forgiveness collar and overlapping speech is scored,
    # the same protocol as the published pyannote figure the threshold matches.
    criterion = _criterion("diarization-error-rate")
    assert criterion["collar_seconds"] == 0.0
    assert criterion["skip_overlap"] is False
    assert criterion["dataset"] == "VoxConverse v0.3 test"
    assert criterion["lower_is_better"] is True


def test_placement_is_a_slot_in_david_agents_master():
    # Mirrors the research_assistant slot: a top-level folder, a CI workflow
    # scoped to it and a service in the monorepo docker-compose.yml.
    placement = MANIFEST["placement"]
    assert placement["repository"] == "TMC-The-Meredith-Collective/david-agents-master"
    assert placement["path"] == "nlp_ta"
    assert placement["ci_workflow"] == ".github/workflows/nlp-ta.yml"
    assert placement["compose_service"] == "nlp_ta"
    assert placement["decided"] == date(2026, 11, 29)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "david-agents-master/nlp_ta" in readme
    assert "agents_of_jarvis" in readme  # the former name, for anyone following old links
