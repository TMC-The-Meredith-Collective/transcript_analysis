# 0003: Names, addresses and entities with two GLiNER models

Date: 2026-12-21. Status: accepted by the owner (model choice, threshold,
pronoun rule and warnings on 2026-12-21).

## Decision

Names and postal addresses are redacted with two pinned GLiNER models run
together over the original text, and the union of their spans is taken:

| Registry name | Model and revision | Licence |
| --- | --- | --- |
| `entities-pii` | E3-JSI/gliner-multi-pii-domains-v1 at `66b7951b1e020535d2f470d4b35bc90149a1ed0d` | Apache-2.0 |
| `entities-general` | urchade/gliner_multi-v2.1 at `443d26d654e0324125a96bebd8e796c14ff2efe6` | Apache-2.0 |
| `entities-backbone-config` | microsoft/mdeberta-v3-base at `a0484667b22365f84929a935b5e50a51f71f159d`, `config.json` only | MIT |

- Labels "person" and "address", threshold 0.3 for redaction.
- Address spans separated only by up to three spaces or punctuation
  characters are joined, so "Rua Augusta 120" and "1100-053 Lisboa" become
  one `[ADDRESS n]`.
- A "name" span is dropped only when the whole span, ignoring case and edge
  punctuation, is a personal pronoun in the detected language
  (`src/nlp_ta/pronouns.py`): personal pronouns, elided pronouns (the span
  stops at the apostrophe, so French "J'habite" gives "J"), first-person
  possessives ("Meine", "我家") and a few indefinites ("nobody"). Address
  spans are never filtered.
- Rule-based patterns find Japanese and Chinese postal addresses
  (`nlp_ta.redact.cjk_addresses`); they run with or without the models.
- Formatted identifiers (email, phone, card, IBAN, IP) win where spans
  overlap, and an address wins over a name; whatever part of a lower-ranked
  span is not covered is still redacted.
- Names and addresses become numbered placeholders, the same number for the
  same value, shared with speaker labels that are detected names.
- The entities stage reports the name and address placeholders as PERSON and
  ADDRESS, plus ORGANIZATION, LOCATION, PRODUCT, DATE and AMOUNT from the
  general model on the redacted text (threshold 0.5), with offsets in the
  redacted text.
- Warnings: `names_not_redacted` only when the models are unavailable or
  fail; `addresses_unreliable` for every language except en, fr, de, pt, it,
  ar and hi. The owner kept it for ja and zh on 2026-12-21, to be revisited
  in phase 5a with hand-labelled data.

`urchade/gliner_multi_pii-v1` was measured but is not registered: its
weights are published only as a pickle (`pytorch_model.bin`).

## The evidence, and its limits

All measurements below use a probe set of 132 call-centre sentences (12 per
tier 1 language, 88 names and 55 addresses) **written and labelled by
Claude, not by hand**. The sample is small, and **threshold 0.3 was chosen
on it**. The hand-labelled evaluation in phase 5 decides whether the result
is good enough; nothing here replaces it. The scripts and results are kept
outside the repository (`~/work/gliner-shortlist` on elmo).

### Model comparison (threshold 0.5, strict spans, GLiNER's own word splitter)

- Names: all three models found 88 of 88 in the languages written with
  spaces; none found any in Japanese, Chinese or Hindi (see word splitting).
- Addresses, strict recall in the six languages the PII models cover:
  E3-JSI 0.60 to 1.00 (0.80 es, 0.60 pt: it stops before the city or postal
  code), urchade PII 0.80 to 1.00, the general model 0.00 (it splits every
  address into pieces).
- The owner's rule (use E3-JSI if within 0.02 of the best in every one of
  those six languages) failed for es and pt, so the owner chose the union
  of E3-JSI and the general model instead.

### The chosen configuration (union, threshold 0.3, joined addresses)

| | Fully hidden |
| --- | --- |
| Models only (owner's `coverage.py`) | 88 of 88 names, 44 of 55 addresses |
| With word splitting, Japanese and Chinese postal patterns and the pronoun rule (the shipped code) | 88 of 88 names, 53 of 55 addresses |

Still visible: the floor and door "3º 2ª" of one Spanish address and the
city of one Russian address. Japanese and Chinese reach 5 of 5 only through
the postal patterns, which need a written prefecture or province (or city
and ward) and a block number; spoken forms of an address often have neither.
That is why ja and zh keep the `addresses_unreliable` warning with es, ru
and every language that was not measured.

### Over-redaction, accepted

At threshold 0.3 the models also hide ordinary words. Personal pronouns
tagged as names ("I", "me", "Ich", "Yo", "私") were the worst case; the
pronoun rule keeps them. Compared on one-word given names that are also
ordinary words ("Will", "May", "Don", "Mia", "Ernst", 57 cases):

| Filter | One-word names hidden | Addresses hidden |
| --- | --- | --- |
| None | 55 of 57 | 53 of 55 |
| Stopword list (rejected) | 39 of 57 | 52 of 55 |
| Pronoun list (chosen) | 55 of 57 | 53 of 55 |

"Bill" and "Art" are missed by the models, not by the filter. Accepted and
not filtered: words the models call addresses, such as "home" or "contact
number", become `[ADDRESS n]`; words that are also common given names
(Spanish "ella" and "mía", Italian "mia", Portuguese "ela") are left off the
pronoun lists, so they are hidden as names; and other words the models tag
as names stay hidden, such as Spanish "Vivo" ("I live") in "Vivo en la
Calle Mayor 3".

Elided pronouns and first-person possessives were added after review
("J'habite" gave "[NAME 1]'habite", "Meine Adresse" lost "Meine", "我家在"
lost "我家"). With them, the probe set still gives 88 of 88 names and 53 of
55 addresses, and the one-word names still 55 of 57.

## How the models load

- Both models read the tokenizer saved with `entities-pii`. On all 132 probe
  sentences it gives the general model identical token ids and identical
  predictions to the mDeBERTa SentencePiece tokenizer, so no separate
  tokenizer entry is needed and `protobuf` (which transformers 5 needs to
  convert the SentencePiece file) is not a dependency.
- GLiNER builds the encoder from `model_name`, a Hub name, and the general
  model has no tokenizer of its own. `nlp_ta.providers.entities` therefore
  builds each model with GLiNER 0.2.x's class methods from local paths: the
  pinned `config.json`, the shared tokenizer and the model's safetensors.
  On the probe set this gives exactly the predictions of
  `GLiNER.from_pretrained` (identical spans, score difference 0). It relies
  on GLiNER internals, so the dependency is pinned to `>=0.2.30,<0.3`.
- GLiNER 0.2.30 is pure Python; its only compiled dependency,
  sentencepiece 0.2.3, publishes wheels for Python 3.12 to 3.15 on Linux and
  Windows.

## Word splitting for Japanese, Chinese and Hindi

GLiNER splits words with `\w+`. That makes a whole run of Japanese or
Chinese text one word, and Python's `\w` excludes Devanagari vowel signs
and virama, so "प्रिया" became six pieces. With that splitter all three
models found nothing in those languages. `WordSplitter` makes each CJK
character a word and keeps Devanagari marks inside their word; with it,
names reach 8 of 8 in ja, zh and hi. Long segments are read in overlapping
windows of 200 words (GLiNER reads at most 384).

## Early WikiANN entity F1 (not the gate)

An early reading on 2026-12-21, not the phase 5a gate: the fetch command
and the gate stay in phase 5a, and nothing was tuned on this data.

- Dataset: unimelb-nlp/wikiann at `f0a3be6dc5564c0cc4150bb660144800a1f539d4`,
  test split, tier 1 languages, stored outside the repository; no dataset
  file is committed. Licence: the dataset card states "unknown" (its
  licensing section reads "More Information Needed"); the text comes from
  Wikipedia, and the labels are silver-standard (projected automatically),
  not hand labels.
- Sample: 200 sentences per language, `random.Random(20261221)`.
- Scored on the original text, as the product finds entities: PERSON from
  the redaction path (both models, threshold 0.3, pronoun rule); ORGANIZATION
  and LOCATION from the entities stage's general-model call (threshold 0.5).
  Strict match: the same span (edge punctuation trimmed) and type.
  Japanese and Chinese, stored one character per token, are rebuilt without
  spaces.

| Language | F1 | Precision | Recall | Gold entities | PER | ORG | LOC | Meets 0.60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | 0.507 | 0.456 | 0.571 | 287 | 0.726 | 0.447 | 0.350 | no |
| es | 0.634 | 0.588 | 0.688 | 234 | 0.771 | 0.469 | 0.663 | yes |
| fr | 0.642 | 0.588 | 0.707 | 256 | 0.750 | 0.467 | 0.700 | yes |
| de | 0.605 | 0.553 | 0.669 | 281 | 0.670 | 0.506 | 0.628 | yes |
| pt | 0.681 | 0.646 | 0.720 | 279 | 0.758 | 0.494 | 0.742 | yes |
| it | 0.688 | 0.637 | 0.748 | 282 | 0.832 | 0.471 | 0.709 | yes |
| ja | 0.263 | 0.258 | 0.268 | 257 | 0.301 | 0.071 | 0.329 | no |
| zh | 0.402 | 0.375 | 0.434 | 265 | 0.506 | 0.292 | 0.348 | no |
| ru | 0.438 | 0.384 | 0.510 | 249 | 0.245 | 0.479 | 0.593 | no |
| ar | 0.439 | 0.400 | 0.487 | 226 | 0.656 | 0.394 | 0.220 | no |
| hi | 0.597 | 0.542 | 0.665 | 251 | 0.673 | 0.372 | 0.658 | no |

Six languages are below 0.60: en, ja, zh, ru, ar and hi. Read with care:
WikiANN writes Russian names surname first with a comma ("Ярамаз ,
Неманья"), which the models find only in part; many gold labels are
doubtful (an Arabic "German town" as a location, spans that include a
bracketed region); and the Japanese sentences keep Wikipedia markup and
draw boundaries differently (新潟市 against 新潟市北区). Strict matching
counts every such boundary difference as both a miss and a false positive.
The entity-f1 gate in phase 5a decides; this reading only says where to
look first.

## Consequences

- Fetching every model is now about 3.5 GB; peak memory with sentiment and
  both entity models is about 4.6 GB on CPU, and each segment takes three
  GLiNER passes of roughly 80 ms on an i9-12900K.
- Logs still carry no transcript text: the provider logs nothing, and the
  pipeline logs counts only (`no-pii-in-logs` tests, offline and with the
  real models).
- The fetch command and the entity F1 gate stay in phase 5a.
