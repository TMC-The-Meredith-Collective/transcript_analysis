"""Shared test configuration.

Model hubs are forced offline for every test run, so a test that would
download a model fails instead of quietly using the network. pytest-socket
(enabled in pyproject.toml) blocks network sockets as well.

Tests other than integration tests also get an empty model directory, so a
machine that has fetched the real models runs the same offline suite as CI.
Integration tests use the real model directory.
"""

import os

import pytest

for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[variable] = "1"


@pytest.fixture(autouse=True)
def _isolated_models(request, tmp_path_factory, monkeypatch):
    if request.node.get_closest_marker("integration"):
        yield
        return
    from nlp_ta.providers.entities import load_entity_models
    from nlp_ta.providers.sentiment import load_sentiment

    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path_factory.mktemp("no-models")))
    load_sentiment.cache_clear()
    load_entity_models.cache_clear()
    yield
    load_sentiment.cache_clear()
    load_entity_models.cache_clear()
