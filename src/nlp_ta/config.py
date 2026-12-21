"""Runtime limits and defaults.

The values mirror agent.yaml, which is the discovery record david-runtime
reads; tests/core/test_config.py fails if the two disagree. They live here as
well because agent.yaml is not shipped inside the installed package.
"""

from __future__ import annotations

MAX_TEXT_FILE_MB = 100
MAX_TEXT_FILE_BYTES = MAX_TEXT_FILE_MB * 1024 * 1024
MAX_SEGMENTS = 50_000

SUMMARY_SENTENCES_DEFAULT = 3
SUMMARY_SENTENCES_MIN = 1
SUMMARY_SENTENCES_MAX = 10

KEYPHRASES_MAX = 10

# Below this confidence a detected language is reported as undetermined
# ("und") with a warning, rather than guessed. Short fragments such as "ok"
# score far below it. A starting value; the Tune phase measures it.
LANGUAGE_CONFIDENCE_FLOOR = 0.5
