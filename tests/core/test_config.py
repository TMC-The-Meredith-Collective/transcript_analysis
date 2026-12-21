"""The runtime limits match the manifest david-runtime reads."""

from pathlib import Path

import yaml

from nlp_ta import config

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = yaml.safe_load((ROOT / "agent.yaml").read_text(encoding="utf-8"))


def test_limits_match_the_manifest():
    limits = MANIFEST["limits"]
    assert config.MAX_TEXT_FILE_MB == limits["max_text_file_mb"]
    assert config.MAX_SEGMENTS == limits["max_segments"]


def test_summary_length_matches_the_invoke_contract():
    described = MANIFEST["invoke"]["request"]["summary_sentences"]
    bounds = (config.SUMMARY_SENTENCES_MIN, config.SUMMARY_SENTENCES_MAX)
    assert f"from {bounds[0]} to {bounds[1]}" in described
    assert f"default {config.SUMMARY_SENTENCES_DEFAULT}" in described
