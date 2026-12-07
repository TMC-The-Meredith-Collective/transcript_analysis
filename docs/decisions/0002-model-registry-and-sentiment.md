# 0002: Pinned model registry, and the sentiment model

Date: 2026-12-04. Status: accepted by the owner (model choice on 2026-12-03).

## Decision

Every neural model nlp_ta uses is registered in `nlp_ta.models.REGISTRY`
with a Hugging Face repository, a full 40-character commit hash, a licence
from the allow-list (Apache-2.0, MIT, CC-BY-4.0, BSD-3-Clause) and the files
to download. `nlp-ta models fetch` is the only code that downloads a model.
Analysis loads from local files only (`local_files_only=True`), and a model
that is missing or incomplete makes its stage report `skipped` with a
warning naming the fetch command.

The sentiment stage uses
[Horizon-Labs/multilingual-sentiment-base](https://huggingface.co/Horizon-Labs/multilingual-sentiment-base)
at revision `527798bdff86b0e3edf1df2a61361879ca41e7ec`: an mmBERT-base
classifier with the labels negative, neutral and positive, covering all 11
tier 1 languages. It replaces
`clapAI/modernBERT-base-multilingual-sentiment` at `baa7f26f...`, which was
pinned first and failed the German regression case.

## Why models are pinned and fetched explicitly

- Reproducibility: a repository name is a moving target; a commit hash is
  not. The same revision gives the same scores, which the `determinism`
  criterion and every evaluation report depend on.
- Supply chain: a pinned revision cannot change under us. Weights are
  downloaded as safetensors only, which cannot execute code on load.
- Licences: each model's licence is recorded and tested against the
  allow-list (`tests/core/test_models.py`) before it can be registered.
- No surprise network use: tests block sockets, CI never downloads a model,
  and analysis never downloads one either. An install without the models
  extra or without a fetched model still runs and says what is missing.
- Integrity: a download lands in a temporary folder and is moved into place
  only when every required file is present, then marked with its revision,
  so an interrupted download never looks usable.

## Why this sentiment model

### The first model failed the German regression case

The regression case "Der Service ist furchtbar und ich bin sehr wütend."
("The service is terrible and I am very angry.") must score negative. The
clapAI model gave it P(positive) = 0.968. It scored "Ich bin sehr wütend."
alone as 0.839 positive. The same result came through the plain
transformers pipeline, with eager and SDPA attention alike, so the cause is
the weights, not our code. The owner chose to replace the model and keep
the test unchanged.

### Shortlist

Searched the Hub for multilingual sentiment classifiers on 2026-12-02 and
kept those with an allow-listed licence, the three labels and all 11 tier 1
languages:

| Excluded | Reason |
| --- | --- |
| cardiffnlp/twitter-xlm-roberta-base-sentiment (and -multilingual), citizenlab/twitter-xlm-roberta-base-sentiment-finetunned | No licence declared |
| tabularisai/multilingual-sentiment-analysis | CC-BY-NC-4.0, not allow-listed |
| lxyuan/distilbert-base-multilingual-cased-sentiments-student | No Russian |
| nlptown/bert-base-multilingual-uncased-sentiment | 1 to 5 stars, six languages |
| agentlans/multilingual-e5-small-aligned-sentiment | One regression score, not three labels |

### Measurements

Each candidate was fetched through `nlp-ta models fetch` (temporary
registry entries, not committed) and run through the production loader on
CPU (i9-12900K, float32). The probe set is 132 clear-cut call-centre
sentences, 12 per tier 1 language (4 negative, 4 neutral, 4 positive),
written and labelled by Claude. These are not hand labels and not a
benchmark: they show gross errors, not expected accuracy. "Published" is
the mean macro-F1 over 15 datasets in 8 languages from Horizon-Labs' own
evaluation files (`eval/this_model.json`, `eval/baselines.json` at the
pinned revision), not reproduced here.

| Model | German case | Probe macro-F1 (worst language) | Main probe error | Published | Disk, ms per sentence, peak RAM |
| --- | --- | --- | --- | --- | --- |
| clapAI modernBERT-base (first pin) | fail | 0.749 (0.45) | mixed | 0.784 | 289 MB, 25.0, 1.6 GB |
| clapAI modernBERT-large | pass | 0.824 (0.58) | neutral read as negative | n/a | 759 MB, 63.2, 3.0 GB |
| clapAI roberta-base | pass | 0.726 (0.53) | neutral read as negative (27 of 44) | n/a | 547 MB, 10.8, 2.6 GB |
| clapAI roberta-large | pass | 0.800 (0.56) | neutral read as negative (21 of 44) | n/a | 1.1 GB, 33.6, 4.2 GB |
| clapAI mmBERT-small | pass | 0.842 (0.56) | neutral read as negative | n/a | 302 MB, 6.9, 1.8 GB |
| **Horizon-Labs base (chosen)** | pass (P(negative) 0.999) | **0.985 (0.92)** | 2 of 132 | **0.791** | 1.2 GB, 15.9, 1.4 GB |
| Horizon-Labs small | pass | 0.977 (0.92) | 3 of 132 | 0.771 | 570 MB, 7.0, 1.2 GB |

Horizon-Labs base has the fewest gross errors and the best published mean,
uses less memory than the first pin, and ships safetensors only. The
downloaded files match the publisher's `SHA256SUMS` (`LICENSE` and
`NOTICE` are not listed there).

## Caveats

- Close on real data. On the publisher's numbers it is nearly level with
  the first pin (0.791 against 0.784 mean macro-F1): better on the MTEB sets
  for Arabic, Chinese, German and Russian, worse on Amazon reviews and
  tweets. Its own scores are below the 0.65 sentiment threshold on Chinese
  reviews (0.613) and French tweets (0.594). The `sentiment-macro-f1` gate
  on the hand-labelled call-centre set (phase 5a) decides whether it is good
  enough; nothing here replaces that measurement.
- Soft labels from a model, not people. Its training labels are
  probabilities from Qwen3.8-27B with a fixed zero-shot instruction, and
  more than half of its roughly 433,000 training texts are synthetic,
  written by the same model; the rest are FineWeb and FineWeb-2 snippets
  (ODC-BY). It inherits that teacher's judgement, including its errors.
- Polarity flip. On the probe set it scored "Ваша поддержка бесполезна, и
  мне никто никогда не перезванивает." ("Your support is useless and nobody
  ever calls me back.") as positive. The small model made the same error in
  Russian and the equivalent one in Arabic. One sentence is not a rate, but
  a negative read as positive is the costliest error for this agent; the
  phase 5a evaluation should report the negative-to-positive confusion
  separately.

## Licence and NOTICE obligation

The model is Apache-2.0. Its `NOTICE` file states that the weights and the
tokenizer derive from mmBERT-base (MIT) and reproduces mmBERT's copyright
and permission notice. Apache-2.0 section 4(d) requires passing on the
NOTICE with any redistribution, and MIT requires keeping its notice with
copies. So:

- The registry downloads `LICENSE` and `NOTICE` with the weights and treats
  a model folder without them as incomplete; a test pins this.
- Whoever redistributes the weights (a container image, a shared volume,
  the jarvis-agents-master slot) passes both files on with them. Phase 6
  mounts models from a volume rather than baking them into the image, which
  keeps this a property of the model folder.

## Consequences

- `pyproject.toml` has a `models` extra (torch, transformers,
  huggingface-hub, safetensors) and mutually exclusive `cpu` and `cuda`
  extras. `cpu` takes torch from the PyTorch CPU index (explicit, torch
  only); `cuda` or neither takes the PyPI wheels, which bundle CUDA on
  Linux. The conflict declaration is required: without it uv applies the
  CPU source to every torch resolution. `UV_TORCH_BACKEND` was not used
  because it applies to the `uv pip` interface only, not to `uv sync` and
  the lockfile.
- CI's `models` job installs `--extra models --extra cpu` on Python 3.12 and
  3.15 and runs the tiny-model tests, with no downloads.
- The probe set and measurement script are kept outside the repository
  (`~/work/sentiment-shortlist` on elmo); they are not an evaluation and
  are not committed as one.

## Alternatives considered

- Keep the first pin and handle the German case some other way: rejected by
  the owner; the regression case stays as written.
- Horizon-Labs small: half the disk and time, about 0.02 lower macro-F1;
  a fallback if latency matters more than accuracy.
- An LLM for sentiment: kept for the opt-in LLM stages; a local classifier
  stays the default so analysis runs offline.
