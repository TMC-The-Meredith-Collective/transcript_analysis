"""Pinned model registry: what each model stage uses, and the one path that downloads.

Every model is pinned to a full commit hash on the Hugging Face Hub, with its
licence recorded. `nlp-ta models fetch` is the only code that touches the
network: it downloads the pinned revision into the model directory and marks
it complete. At run time providers load from that directory with local files
only, so analysis never downloads anything.

The model directory is NLP_TA_MODEL_DIR when set, otherwise a per-user cache
folder. A gated model needs a Hugging Face token in HF_TOKEN at fetch time
only; it is read by huggingface_hub and never logged or printed.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from nlp_ta.errors import ProviderUnavailable
from nlp_ta.stages import Stage

MODEL_DIR_ENV = "NLP_TA_MODEL_DIR"
_MARKER = ".nlp_ta_complete"
_INSTALL_HINT = "Install the model extra with: pip install 'nlp-ta[models]'"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    stage: Stage
    provider: str
    repo_id: str
    revision: str
    license: str
    # Files to download, and the subset that must be present afterwards.
    allow_patterns: tuple[str, ...]
    required_files: tuple[str, ...]
    gated: bool = False


REGISTRY: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            name="sentiment",
            stage=Stage.SENTIMENT,
            provider="transformers-sentiment",
            # Decision 0002. NOTICE carries mmBERT's MIT licence and must be
            # passed on with the weights (Apache-2.0 section 4(d)).
            repo_id="Horizon-Labs/multilingual-sentiment-base",
            revision="527798bdff86b0e3edf1df2a61361879ca41e7ec",
            license="apache-2.0",
            allow_patterns=(
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "LICENSE",
                "NOTICE",
            ),
            required_files=("config.json", "model.safetensors", "LICENSE", "NOTICE"),
        ),
        # Decision 0003. Names and addresses are redacted with the union of
        # these two GLiNER models; the general one also finds the entities.
        ModelSpec(
            name="entities-pii",
            stage=Stage.ENTITIES,
            provider="gliner",
            repo_id="E3-JSI/gliner-multi-pii-domains-v1",
            revision="66b7951b1e020535d2f470d4b35bc90149a1ed0d",
            license="apache-2.0",
            allow_patterns=(
                "gliner_config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "spm.model",
                "added_tokens.json",
            ),
            required_files=(
                "gliner_config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
        ),
        ModelSpec(
            name="entities-general",
            stage=Stage.ENTITIES,
            provider="gliner",
            repo_id="urchade/gliner_multi-v2.1",
            revision="443d26d654e0324125a96bebd8e796c14ff2efe6",
            license="apache-2.0",
            # No tokenizer of its own: it reads the one saved with entities-pii.
            allow_patterns=("gliner_config.json", "model.safetensors"),
            required_files=("gliner_config.json", "model.safetensors"),
        ),
        ModelSpec(
            name="entities-backbone-config",
            stage=Stage.ENTITIES,
            provider="gliner",
            repo_id="microsoft/mdeberta-v3-base",
            revision="a0484667b22365f84929a935b5e50a51f71f159d",
            license="mit",
            # The encoder's configuration only; GLiNER builds the encoder
            # from it and loads its own weights. No model weights.
            allow_patterns=("config.json",),
            required_files=("config.json",),
        ),
    )
}


def model_root() -> Path:
    if configured := os.environ.get(MODEL_DIR_ENV):
        return Path(configured)
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "nlp_ta" / "models"
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "nlp_ta" / "models"


def model_path(spec: ModelSpec) -> Path:
    return model_root() / spec.name / spec.revision


def is_present(spec: ModelSpec) -> bool:
    path = model_path(spec)
    marker = path / _MARKER
    return marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec.revision


def require(name: str) -> tuple[ModelSpec, Path]:
    """The spec and local path of a downloaded model, or ProviderUnavailable."""
    spec = REGISTRY[name]
    if not is_present(spec):
        raise ProviderUnavailable(
            "model_not_downloaded",
            f"The {name} model is not downloaded. Run: nlp-ta models fetch {name}",
        )
    return spec, model_path(spec)


def fetch(spec: ModelSpec, *, token: str | None = None) -> Path:
    """Download the pinned revision of a model; return its local path.

    The files land in a temporary folder beside the target and move into
    place only when every required file is present, so an interrupted or
    incomplete download never looks like a usable model.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ProviderUnavailable(
            "models_extra_missing", f"Downloading models needs huggingface_hub. {_INSTALL_HINT}"
        ) from None
    target = model_path(spec)
    if is_present(spec):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".partial-"))
    try:
        snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            local_dir=str(staging),
            allow_patterns=list(spec.allow_patterns),
            token=token,
        )
        missing = [name for name in spec.required_files if not (staging / name).is_file()]
        if missing:
            raise ProviderUnavailable(
                "model_incomplete",
                f"The {spec.name} download is missing {', '.join(missing)}; nothing was installed.",
            )
        (staging / _MARKER).write_text(spec.revision, encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return target


def status() -> list[dict[str, object]]:
    """Every registered model with its pin, licence and whether it is downloaded."""
    return [
        {
            "name": spec.name,
            "stage": spec.stage.value,
            "provider": spec.provider,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "license": spec.license,
            "gated": spec.gated,
            "present": is_present(spec),
            "path": str(model_path(spec)),
        }
        for spec in REGISTRY.values()
    ]
