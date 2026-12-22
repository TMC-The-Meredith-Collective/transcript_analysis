# nlp_ta

Multilingual analysis of text and voice transcripts. nlp_ta takes a call,
meeting or interview transcript, or the audio itself, identifies the
language, redacts personal data, and returns sentiment, entities,
keyphrases, topics, a summary and speaker statistics as one typed result.

## Names

The repository lives at
[TMC-The-Meredith-Collective/transcript_analysis](https://github.com/TMC-The-Meredith-Collective/transcript_analysis).
It was transferred and renamed from `RussypherIOIIOI/nlp_ta` on 2026-11-29;
GitHub redirects the old URLs, but new clones should use the new one.

Inside the code the name stays `nlp_ta`, on purpose:

| What | Name |
| --- | --- |
| Python package (`import`) | `nlp_ta` |
| Distribution on install | `nlp-ta` |
| Command line | `nlp-ta` |
| Manifest name (`agent.yaml`) and david-agents-master slot | `nlp_ta` |

A repository's name does not affect any of these, so the rename changed no
behaviour. Renaming them as well would change the import path, the command
and the planned slot for no functional gain, so they were kept.

## Status

This is the rebuild of the original desktop application, which lives in
[`legacy/`](legacy/) until the rebuild matches it on English. The rebuild
follows the D.A.V.I.D. Agent Foundry lifecycle:

| Phase | State |
| --- | --- |
| 0. Make main safe | Done in pull request #1 |
| 1. Define | Done in pull request #2: result schema, language policy, manifest, success criteria, regression cases |
| 2. Build: text core | Done in pull request #3: ingest, language ID, redaction, keyphrases, summaries, telecom terms, CLI |
| 2b. Build: model providers | In progress. Sentiment done in pull request #5 (decision 0002). Names, addresses and entities on `claude/entities` (decision 0003); then topics, GlotLID, SaT segmentation |
| 3. Build: voice | Planned |
| 4. Tune, 5. Evaluate, 6. Deploy, 7. Monitor and place | Planned |

The text core analyses text transcripts offline, with no model downloads.
Sentiment, entities and name and address redaction use pinned local models
once they are fetched (see Models). Without them, and for topics until its
provider lands, the stage reports `skipped` (redaction falls back to the
formatted identifiers) with a warning naming the fix. No stage returns a
made-up score.

## Quickstart

```
uv sync
uv run nlp-ta analyze samples/call_en.txt --summary-sentences 2
uv run nlp-ta analyze samples/llamada_es.vtt --output result.json
```

The command prints one `AnalysisResult` as JSON. Accepted inputs are plain
text with `Speaker: text` turns, WebVTT, SRT, CSV with a header row (`text`
plus optional `speaker`, `start`, `end`), and JSON segment lists such as
Whisper writes. `--language` skips detection when the language is known.

What runs offline, by stage:

| Stage | Offline provider | Notes |
| --- | --- | --- |
| ingest | built in | Unicode speaker labels, VTT voice tags, CRLF, bad rows and cues skipped with warnings |
| language_id | py3langid | Below 0.5 confidence the language is `und`, with a warning |
| redact | built in, phonenumbers; GLiNER models (see Models) | Email, phone, Luhn-checked cards, IBAN mod 97, IP addresses, Japanese and Chinese postal addresses; names and addresses with the models; every tier |
| segment | rule-based splitter | Latin, Cyrillic, Arabic, Devanagari and CJK terminators, abbreviations |
| keyphrases | frequency baseline | Stopwords from stopwords-iso; telecom terms are never stopwords |
| summary | extractive | Highest-weighted sentences in order; each cites its segment |
| domain | telecom term lists | en, es, pt, fr, de, it; other languages skip with a warning |
| report | built in | Segments, words (characters for zh and ja) and talk time per speaker |
| sentiment | pinned model (see Models) | Skipped with `models_extra_missing` or `model_not_downloaded` until installed and fetched |
| entities | pinned GLiNER models (see Models) | People and addresses (as their placeholders), organisations, locations, products, dates, amounts; skipped with `provider_unavailable` without the models |
| topics | none yet | Skipped with `provider_unavailable` |

Redaction limits, stated on every result as warnings where they apply:

- Names and postal addresses are redacted with two GLiNER models (decision
  0003) and become numbered placeholders, `[NAME 1]`, `[ADDRESS 2]`: the same
  number for the same value, shared with speaker labels that are detected
  names. Without the models (or if they fail), only the formatted
  identifiers and Japanese and Chinese postal addresses are redacted, and the
  result carries a `names_not_redacted` warning.
- Postal addresses are not reliably redacted in every language: results in
  any language other than en, fr, de, pt, it, ar and hi carry an
  `addresses_unreliable` warning. Those seven fully hid every address in a
  small probe set labelled by Claude, not by hand (decision 0003).
- The models also hide some ordinary words: "home" or "contact number" can
  become `[ADDRESS n]`, and Spanish "Vivo" ("I live") can become `[NAME n]`.
  Pronouns and first-person possessives tagged as names ("I", "Ich", "私",
  the "J" of "J'habite", "Meine", "我家") are kept; those that are also
  common given names (Spanish "ella" and "mía", Italian "mia") are not, so
  they are hidden.
- Phone numbers written without a `+` are found in the national formats of
  the transcript language's countries (`src/nlp_ta/data/phone_regions.yaml`).
  A national-format number from an unrelated country is indistinguishable
  from an order or account number and is not redacted; international
  numbers are found whatever the language. Languages with no country of
  their own, and undetermined text, get a `phone_regions_unknown` warning.
Errors go to stderr as JSON with a stable `code`; logs are JSON lines with
the run's `trace_id` and never contain transcript text.

## Models

Stages that need a neural model use one pinned in `src/nlp_ta/models.py`
(`REGISTRY`): a Hugging Face repository, a full commit hash and a licence
from the allow-list (Apache-2.0, MIT, CC-BY-4.0, BSD-3-Clause). Analysis
loads models from local files only and never downloads; `nlp-ta models
fetch` is the only command that uses the network. Decision 0002 explains
why, and why this sentiment model.

```
uv sync --extra models                # torch from PyPI (bundles CUDA on Linux)
uv sync --extra models --extra cpu    # CPU-only torch from the PyTorch index
uv run nlp-ta models list             # each model, its pin, licence and whether it is present
uv run nlp-ta models fetch sentiment  # download the pinned revision (all models when no name is given)
uv run nlp-ta models fetch entities-pii entities-general entities-backbone-config
```

`cpu` and `cuda` are mutually exclusive extras; with neither, torch comes
from PyPI. A gated model reads its token from `HF_TOKEN` at fetch time only.

| Model | Stage | Repository and revision | Licence | Disk |
| --- | --- | --- | --- | --- |
| `sentiment` | sentiment | [Horizon-Labs/multilingual-sentiment-base](https://huggingface.co/Horizon-Labs/multilingual-sentiment-base) at `527798bdff86b0e3edf1df2a61361879ca41e7ec` | Apache-2.0, with a NOTICE carrying mmBERT's MIT licence | 1.2 GB |
| `entities-pii` | redact, entities | [E3-JSI/gliner-multi-pii-domains-v1](https://huggingface.co/E3-JSI/gliner-multi-pii-domains-v1) at `66b7951b1e020535d2f470d4b35bc90149a1ed0d` | Apache-2.0 | 1.1 GB |
| `entities-general` | redact, entities | [urchade/gliner_multi-v2.1](https://huggingface.co/urchade/gliner_multi-v2.1) at `443d26d654e0324125a96bebd8e796c14ff2efe6` (safetensors only) | Apache-2.0 | 1.1 GB |
| `entities-backbone-config` | redact, entities | [microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) at `a0484667b22365f84929a935b5e50a51f71f159d`, `config.json` only, no weights | MIT | 44 KB |

The two GLiNER models share the tokenizer saved with `entities-pii`, and
GLiNER builds their mDeBERTa encoder from the pinned `config.json`, so
nothing is downloaded when they load. Redaction runs both; the entities
stage runs the general one again on the redacted text.

The fetch also downloads the model's `LICENSE` and `NOTICE`, and a model
folder without them is not treated as present. If you redistribute the
weights (for example in a container image or a shared volume), pass both
files on with them.

- Where models are stored: `NLP_TA_MODEL_DIR` when set, otherwise
  `~/.cache/nlp_ta/models` (`%LOCALAPPDATA%\nlp_ta\models` on Windows), one
  folder per model and revision. A download goes to a temporary folder and
  is moved into place only when every required file is present.
- Device: CPU in float32 by default. Set `NLP_TA_DEVICE=cuda` (or another
  torch device name) to run on a GPU; this needs the PyPI torch, not
  `--extra cpu`.
- Measured on elmo (i9-12900K, CPU): sentiment alone about 1.5 GB peak
  memory and 16 ms per short sentence after a load of about 4.5 seconds.
  With the entity models as well, about 4.6 GB peak and roughly 80 ms per
  sentence for each GLiNER pass (three passes per segment).

### Running the model checks

The offline suite never needs a model: it uses tiny local fixtures and
blocks the network. The integration tests use the real models:

```
uv sync --extra models
uv run nlp-ta models fetch
uv run pytest -m integration
uv run pytest tests/regression -m 'not legacy' --runxfail
NLP_TA_DEVICE=cuda uv run pytest -m integration   # on a GPU
```

CI runs the tiny-model tests with CPU-only torch in the `models` job; it
never downloads a model.

## What the Define phase fixes in place

- **The result.** `src/nlp_ta/schema.py` defines `AnalysisResult`, the one
  typed object every interface returns. Its JSON Schema is committed in
  [`schema/analysis_result.schema.json`](schema/analysis_result.schema.json),
  and a test fails if the two drift apart. A stage that did not run for a
  language is empty with a warning, never a made-up neutral score.
- **Languages.** No open models cover every language, so the pipeline
  commits to tiers (`src/nlp_ta/languages.py`). Tier 1 targets English,
  Spanish, French, German, Portuguese, Italian, Japanese, Chinese, Russian,
  Arabic and Hindi; each keeps its place only if it passes the evaluation
  thresholds, and they are validated in the order set in `VALIDATION_ORDER`,
  English first. Other languages get the stages their providers support.
- **The manifest.** [`agent.yaml`](agent.yaml) is the agent's discovery
  record for david-runtime. [`system_prompt.md`](system_prompt.md) is used
  only by the opt-in LLM stages, which receive redacted text.
- **Python 3.12 to 3.15.** Every default component installs on all four, on
  Linux and Windows, and CI requires all four. Five planned components did
  not, and were replaced; [decision 0001](docs/decisions/0001-python-3-15-stack.md)
  records why and what changed.
- **Service address.** The API listens on `127.0.0.1:8002` by default: 8000
  and 8001 belong to insight-agent and research_assistant.
- **Stage status and redaction.** Every result records a status for each
  pipeline stage (`src/nlp_ta/stages.py`), and a skipped or failed stage
  needs a warning, so a stage that found nothing is distinguishable from one
  that never ran. Redaction runs for every language tier, and a result
  without it is rejected.
- **Success criteria.** [`evals/criteria.yaml`](evals/criteria.yaml) lists
  what each later phase must pass. The six model-quality thresholds were
  confirmed on 2026-11-29 and a test pins them; the diarization threshold is
  still proposed.
- **Regression cases.** Every defect reproduced in the review is a case in
  `tests/regression/`. The legacy tests prove each defect exists in the old
  code; the rebuild tests are strict expected failures that Build must turn
  green.

## Development

Requires Python 3.12 to 3.15 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The legacy regression tests need the legacy application's dependencies and
NLTK data, so they are excluded by default:

```
python -m venv .venv-legacy && . .venv-legacy/bin/activate
pip install -r legacy/requirements-dev.txt pydantic pyyaml pytest-socket
python -m pytest -m legacy tests/regression/test_legacy_defects.py
```

After changing a model in `schema.py`, regenerate the committed schema:

```
uv run python -m nlp_ta.schema --write schema/analysis_result.schema.json
```

## Layout

```
src/nlp_ta/        package
  schema.py          result contract       pipeline.py   stage orchestration
  ingest.py          file parsers          text.py       normalise, split, tokenise
  language_id.py     detection and tiers   redact.py     PII recognizers
  analysis.py        keyphrases, summary   domain.py     telecom terms (data/)
  models.py          model registry        providers/    sentiment and entity models
  pronouns.py        pronoun lists         cli.py        nlp-ta command
  observability.py   JSON logs
schema/            committed JSON Schema of AnalysisResult
samples/           synthetic transcripts for the quickstart
tests/core/        unit and end-to-end tests for the text core and providers
tests/integration/ tests against the real models (marker: integration)
tests/schema/      contract tests for the schema, language policy, manifest and criteria
tests/regression/  one case per defect found in the review
evals/             success criteria; the evaluation runner arrives in Phase 5
docs/decisions/    architecture decisions, with evidence
agent.yaml         agent manifest
system_prompt.md   prompt for the opt-in LLM stages
legacy/            the original desktop application
```

## Placement

Decided by the owner on 2026-11-29: a slot inside
[david-agents-master](https://github.com/TMC-The-Meredith-Collective/david-agents-master)
at `david-agents-master/nlp_ta`, laid out like the `research_assistant` slot.
The monorepo was called agents_of_jarvis when the decision was made; the owner
renamed it and moved it to the organization, and the slot is unchanged. That
means a top-level `nlp_ta/` folder, a CI workflow at
`.github/workflows/nlp-ta.yml` scoped to `nlp_ta/**`, and an `nlp_ta`
service in the monorepo `docker-compose.yml` on port 8002. david-runtime
discovers it through `agent.yaml`.

This repository stays the workbench until the agent meets its Definition of
Done; it then moves into the slot, with its history, in the Monitor and
place phase. Two slot conventions need a deliberate exception then:
`research_assistant` builds on a `python:3.11-slim` image and CI runs 3.12
only, while nlp_ta requires Python 3.12 or later and is tested on 3.12 to
3.15. And because transcripts carry personal data, the compose entry will
publish the port on `127.0.0.1:8002` rather than all host interfaces.

## Build Log

| Date | Who | What |
| --- | --- | --- |
| 2026-11-05 | Claude | Review of `main` at 06591b2 (runtime, security, application layer, stack research) and the overhaul plan |
| 2026-11-28 | Claude | Phase 0: removed the runtime install and TLS bypass (pull request #1, merged by the owner) |
| 2026-11-28 | Claude | Define: legacy move, result schema, language tiers, manifest, criteria, regression cases |
| 2026-11-29 | Owner, Claude | Owner confirmed thresholds, tier 1 languages, Python 3.15 support and port 8002; Claude replaced five components that lack 3.15 support (decision 0001) |
| 2026-11-29 | Owner, Claude | Owner set the diarization threshold to 11.2% strict on VoxConverse v0.3 and chose a slot in agents_of_jarvis; Claude tested pyannote on Python 3.15 (it does not run) and reopened the diarization provider in decision 0001 |
| 2026-11-29 | Claude | Build, text core: parsers, normalisation and splitting, offline language ID, redaction, keyphrases, extractive summary, telecom terms, pipeline, JSON logging, CLI; 10 of the 11 regression cases pass; the German and Japanese sentiment case waits for the model providers |
| 2026-11-29 | Owner, Claude | Owner transferred the repository to TMC-The-Meredith-Collective and renamed it transcript_analysis; the package, command, manifest and slot keep the name nlp_ta, documented under Names. The owner also renamed agents_of_jarvis to TMC-The-Meredith-Collective/jarvis-agents-master; the placement record follows it |
| 2026-11-30 | Claude | Landed the rename documentation and added `CLAUDE.md` for coding agents, checked against the code on `main` |
| 2026-12-04 | Owner, Claude | Model providers, sentiment: model registry and `nlp-ta models list/fetch`; CPU-only torch extra and a `models` CI job. The first pinned model (clapAI modernBERT-base) scored the German regression case positive; Claude shortlisted and measured six replacements and the owner chose Horizon-Labs multilingual-sentiment-base (decision 0002) |
| 2026-12-21 | Owner, Claude | Model providers, entities: names and postal addresses redacted with the union of two GLiNER models at threshold 0.3 (owner's choice after Claude measured three on a small probe set it labelled), a personal pronoun rule, in-project word splitting for Japanese, Chinese and Hindi, and rule-based Japanese and Chinese postal addresses; the entities stage; an early WikiANN entity F1 reading (decision 0003) |
