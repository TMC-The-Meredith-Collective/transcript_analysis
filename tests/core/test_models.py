"""The pinned model registry and the only path that downloads models."""

import re
import sys
import types
from pathlib import Path

import pytest
import yaml

from nlp_ta import models
from nlp_ta.errors import ProviderUnavailable
from nlp_ta.stages import Stage

ROOT = Path(__file__).resolve().parents[2]


def test_every_model_is_pinned_to_a_full_commit_hash_with_a_licence():
    for spec in models.REGISTRY.values():
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), spec.name
        assert spec.license in {"apache-2.0", "mit", "cc-by-4.0", "bsd-3-clause"}, spec.name
        assert spec.allow_patterns, spec.name


def test_sentiment_model_is_registered_for_the_sentiment_stage():
    spec = models.REGISTRY["sentiment"]
    assert spec.stage is Stage.SENTIMENT
    assert spec.repo_id == "Horizon-Labs/multilingual-sentiment-base"
    assert spec.revision == "527798bdff86b0e3edf1df2a61361879ca41e7ec"
    assert spec.license == "apache-2.0"


def test_sentiment_model_keeps_its_licence_and_notice_beside_the_weights():
    # Apache-2.0 section 4(d): redistributing the weights means passing on
    # NOTICE, which also carries mmBERT's MIT licence. Requiring both files
    # means a usable model folder always has them.
    spec = models.REGISTRY["sentiment"]
    for name in ("LICENSE", "NOTICE"):
        assert name in spec.allow_patterns
        assert name in spec.required_files


def test_no_model_downloads_pickled_weights():
    # Pickle files can run code when loaded; weights come as safetensors only.
    for spec in models.REGISTRY.values():
        for pattern in spec.allow_patterns:
            assert not pattern.endswith((".bin", ".pt", ".pth", ".pkl", ".ckpt")), spec.name


def test_entity_models_are_registered_with_their_pins_and_licences():
    expected = {
        "entities-pii": (
            "E3-JSI/gliner-multi-pii-domains-v1",
            "66b7951b1e020535d2f470d4b35bc90149a1ed0d",
            "apache-2.0",
        ),
        "entities-general": (
            "urchade/gliner_multi-v2.1",
            "443d26d654e0324125a96bebd8e796c14ff2efe6",
            "apache-2.0",
        ),
        "entities-backbone-config": (
            "microsoft/mdeberta-v3-base",
            "a0484667b22365f84929a935b5e50a51f71f159d",
            "mit",
        ),
    }
    for name, (repo_id, revision, license_id) in expected.items():
        spec = models.REGISTRY[name]
        assert (spec.repo_id, spec.revision, spec.license) == (repo_id, revision, license_id)
        assert spec.stage is Stage.ENTITIES
        assert spec.provider == "gliner"
    # Both GLiNER models read the tokenizer saved with the PII model, which
    # gives identical token ids and predictions (decision 0003).
    assert "tokenizer.json" in models.REGISTRY["entities-pii"].required_files
    assert models.REGISTRY["entities-general"].allow_patterns == (
        "gliner_config.json",
        "model.safetensors",
    )


def test_the_backbone_entry_downloads_its_configuration_only():
    spec = models.REGISTRY["entities-backbone-config"]
    assert spec.allow_patterns == ("config.json",)
    assert spec.required_files == ("config.json",)


def test_manifest_lists_every_registered_provider():
    manifest = yaml.safe_load((ROOT / "agent.yaml").read_text(encoding="utf-8"))
    providers = set(manifest["model"]["local_providers"])
    assert {spec.provider for spec in models.REGISTRY.values()} <= providers


def test_model_root_honours_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    spec = models.REGISTRY["sentiment"]
    assert models.model_root() == tmp_path
    assert models.model_path(spec) == tmp_path / "sentiment" / spec.revision
    assert not models.is_present(spec)


def _fake_hub(monkeypatch, calls, *, files=None):
    def snapshot_download(*, repo_id, revision, local_dir, allow_patterns, **kwargs):
        calls.append(
            {"repo_id": repo_id, "revision": revision, "allow_patterns": allow_patterns, **kwargs}
        )
        for name in allow_patterns if files is None else files:
            Path(local_dir, name).write_text("x", encoding="utf-8")
        return local_dir

    module = types.SimpleNamespace(snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


def test_fetch_downloads_the_pinned_revision_and_marks_it_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    calls = []
    _fake_hub(monkeypatch, calls)
    spec = models.REGISTRY["sentiment"]
    path = models.fetch(spec)
    assert calls[0]["repo_id"] == spec.repo_id and calls[0]["revision"] == spec.revision
    assert calls[0]["allow_patterns"] == list(spec.allow_patterns)
    assert path == models.model_path(spec) and models.is_present(spec)
    assert not list(tmp_path.glob("**/.partial*"))


def test_fetch_that_misses_required_files_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    _fake_hub(monkeypatch, [], files=("README.md",))
    spec = models.REGISTRY["sentiment"]
    with pytest.raises(ProviderUnavailable) as caught:
        models.fetch(spec)
    assert caught.value.code == "model_incomplete"
    assert not models.is_present(spec)
    assert not any(tmp_path.rglob("*.safetensors"))


def test_fetch_without_the_models_extra_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ProviderUnavailable) as caught:
        models.fetch(models.REGISTRY["sentiment"])
    assert caught.value.code == "models_extra_missing"
    assert "nlp-ta[models]" in caught.value.message


def test_status_reports_presence_without_touching_the_network(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    (entry,) = [row for row in models.status() if row["name"] == "sentiment"]
    assert entry["present"] is False
    assert entry["revision"] == models.REGISTRY["sentiment"].revision


def test_require_names_the_fetch_command_when_a_model_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    with pytest.raises(ProviderUnavailable) as caught:
        models.require("sentiment")
    assert caught.value.code == "model_not_downloaded"
    assert "nlp-ta models fetch sentiment" in caught.value.message
