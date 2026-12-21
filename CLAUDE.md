# transcript_analysis (package nlp_ta)

Multilingual transcript analyst for text and voice. The repository is
TMC-The-Meredith-Collective/transcript_analysis; the Python package, command,
distribution and manifest are named `nlp_ta` / `nlp-ta` on purpose (see the
README's Names section). Destination: the `nlp_ta` slot in
TMC-The-Meredith-Collective/david-agents-master.

## Commands

```
uv sync --locked                      # default environment
uv run ruff check . && uv run ruff format --check .
uv run pytest                         # offline suite; network is blocked by pytest-socket
uv run pytest tests/regression -m 'not legacy and not integration' --runxfail
uv run nlp-ta analyze samples/call_en.txt
uv run nlp-ta schema                  # print the result JSON Schema
```

The `regression-cases` criterion runs
`uv run pytest -q tests/regression -m 'not legacy' --runxfail`, which also
selects the `integration` cases. The German and Japanese sentiment case is
one of them and fails until the sentiment model provider lands (phase 2b);
the offline form above is the one that passes today.

Test on Python 3.12 and 3.15 before opening a pull request (CI runs 3.12
to 3.15). Keep one environment per version outside the repository:

```
UV_PROJECT_ENVIRONMENT=~/.venvs/transcript_analysis-3.12 uv run --python 3.12 pytest
UV_PROJECT_ENVIRONMENT=~/.venvs/transcript_analysis-3.15 uv run --python 3.15 pytest
```

The core has no model dependencies. Model providers (and their optional
extra and `nlp-ta models` commands) arrive in phase 2b.

## Where things are

- `src/nlp_ta/`: `pipeline.py` (stage order and statuses), `ingest.py`,
  `language_id.py`, `redact.py`, `analysis.py` (keyphrases, summary,
  provider hooks), `observability.py` (JSON logging), `cli.py`, and
  `schema.py` (frozen pydantic contract `AnalysisResult`, exported to
  `schema/analysis_result.schema.json`).
- `agent.yaml`: manifest; `tests/schema/test_manifest.py` pins it.
- `system_prompt.md` and `src/nlp_ta/llm_contract.py`: the opt-in LLM stages
  and the response objects they must return.
- `evals/criteria.yaml`: success criteria, thresholds and the command that
  verifies each. Confirmed thresholds are never lowered.
- `docs/decisions/`: decision records; 0001 explains the Python 3.15 stack.
- `legacy/`: the original desktop app, kept until English parity.

## Rules specific to this project

- Every stage reports `completed`, `skipped`, `failed` or `not_applicable`;
  a missing model or extra means `skipped` with a warning naming the fix,
  never a made-up result.
- Every default dependency must install on Python 3.12 to 3.15 on Linux and
  Windows without a compiler (decision 0001). Check before adding one.
- Models are pinned to a full commit hash with an allow-listed licence and
  downloaded only by an explicit fetch command, never in tests or CI. Tests
  use tiny local fixtures or are marked `integration`.
- Redaction runs before every later stage, so sentiment, entities, summaries
  and LLM calls see redacted text only. Logs are structured JSON with
  allow-listed fields; never log transcript text or exception messages,
  only exception types.
- No emojis anywhere. Record each phase in the README Build Log.
