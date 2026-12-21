"""Offline analysis: keyphrases, extractive summaries and the sentiment entry point.

Keyphrases and summaries here are statistical and deterministic. They need
no model, so they run in tests and CI; the planned KeyBERT and LLM providers
replace them when installed and measured. Sentiment uses the pinned
multilingual classifier (nlp_ta.providers.sentiment); it has no honest
statistical fallback across languages, so without the model it raises
ProviderUnavailable and the stage is reported as skipped.

Callers pass redacted text. Placeholders are removed before counting.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from collections.abc import Sequence

from nlp_ta.config import KEYPHRASES_MAX
from nlp_ta.domain import lexicon_words
from nlp_ta.errors import ProviderUnavailable
from nlp_ta.languages import primary_subtag
from nlp_ta.providers import sentiment as sentiment_provider
from nlp_ta.redact import strip_placeholders
from nlp_ta.schema import (
    Keyphrase,
    SegmentSentiment,
    SentimentLabel,
    SentimentResult,
    SentimentScore,
    Summary,
    SummarySentence,
)
from nlp_ta.stopwords import stopwords
from nlp_ta.text import split_sentences, tokens

KEYPHRASE_PROVIDER = "keyphrase-frequency"
SUMMARY_METHOD = "extractive-frequency"
_MAX_PHRASE_WORDS = 3
_CJK = frozenset({"ja", "zh"})


def _is_cjk_token(token: str) -> bool:
    name = unicodedata.name(token[0], "")
    return name.startswith(("CJK", "HIRAGANA", "KATAKANA"))


def _content(token: str, stop: frozenset[str], language: str) -> bool:
    """Whether a token can be part of a keyphrase or carry summary weight."""
    if token in stop:
        return False
    if any(char.isdigit() for char in token):
        # Numbers and codes are not keyphrases, except telecom terms such as 4g.
        return token in lexicon_words(language)
    if _is_cjk_token(token):
        if language == "ja":
            # Hiragana runs are mostly particles and inflections.
            return len(token) >= 2 and not unicodedata.name(token[0], "").startswith("HIRAGANA")
        return len(token) >= 2
    return len(token) >= 2


def _chinese_pieces(token: str, stop: frozenset[str]) -> list[str]:
    """Cut a run of Han characters at single-character stopwords such as 的 and 了."""
    pieces, current = [], ""
    for char in token:
        if char in stop:
            if current:
                pieces.append(current)
            current = ""
        else:
            current += char
    if current:
        pieces.append(current)
    out = []
    for piece in pieces:
        # Without a dictionary, long runs are split into two-character words,
        # the most common length of a Chinese word.
        out.extend([piece] if len(piece) <= 4 else _pairs(piece))
    return out


def _pairs(run: str) -> list[str]:
    """Two-character pieces; an odd run ends with one three-character piece."""
    pieces = [run[i : i + 2] for i in range(0, len(run) - 1, 2)]
    if len(run) % 2:
        pieces[-1] += run[-1]
    return pieces


def _fragments(text: str) -> list[str]:
    """Sentence pieces between punctuation marks: keyphrases never cross them."""
    pieces, current = [], []
    for char in text:
        if unicodedata.category(char)[0] in {"P", "S"} or char == "\n":
            pieces.append("".join(current))
            current = []
        else:
            current.append(char)
    pieces.append("".join(current))
    return [piece for piece in pieces if piece.strip()]


def _candidates(text: str, language: str) -> list[tuple[str, ...]]:
    code = primary_subtag(language)
    stop = stopwords(code)
    phrases: list[tuple[str, ...]] = []
    for fragment in _fragments(strip_placeholders(text)):
        words = tokens(fragment, code)
        if code == "zh":
            words = [
                piece
                for word in words
                for piece in (_chinese_pieces(word, stop) if _is_cjk_token(word) else [word])
            ]
        if code in _CJK:
            # Words are not separated by spaces, so each content token stands alone.
            phrases.extend((word,) for word in words if _content(word, stop, code))
            continue
        run: list[str] = []
        for word in [*words, ""]:
            if word and _content(word, stop, code):
                run.append(word)
                continue
            for start in range(0, len(run), _MAX_PHRASE_WORDS):
                phrases.append(tuple(run[start : start + _MAX_PHRASE_WORDS]))
            run = []
    return phrases


def keyphrases(text: str, language: str, limit: int = KEYPHRASES_MAX) -> list[Keyphrase]:
    """Ranked keyphrases with scores in (0, 1], the best scoring 1.

    A phrase scores the mean document frequency of its words times how often
    the phrase itself occurs, so repeated content outranks one-off words.
    """
    candidates = _candidates(text, language)
    if not candidates:
        return []
    word_frequency = Counter(word for phrase in candidates for word in phrase)
    phrase_frequency = Counter(candidates)
    first_seen = {phrase: position for position, phrase in reversed(list(enumerate(candidates)))}
    scores = {
        phrase: count * sum(word_frequency[word] for word in phrase) / len(phrase)
        for phrase, count in phrase_frequency.items()
    }
    top = max(scores.values())
    ranked = sorted(scores, key=lambda phrase: (-scores[phrase], first_seen[phrase]))[:limit]
    joiner = "" if primary_subtag(language) in _CJK else " "
    return [
        Keyphrase(text=joiner.join(phrase), score=round(scores[phrase] / top, 6))
        for phrase in ranked
    ]


def summarise(
    segments: Sequence[tuple[int, str]], language: str, max_sentences: int
) -> Summary | None:
    """Extractive summary: the highest-weighted sentences, in transcript order.

    `segments` are (segment number, redacted text) pairs. A sentence weighs
    the summed frequency of its content words divided by the square root of
    their number, which favours informative sentences without simply
    favouring long ones. Each summary sentence cites its segment.
    """
    code = primary_subtag(language)
    stop = stopwords(code)
    sentences = [
        (number, sentence)
        for number, text in segments
        for sentence in split_sentences(text, code)
        if strip_placeholders(sentence).strip()
    ]
    if not sentences:
        return None
    content = [
        [word for word in tokens(strip_placeholders(sentence), code) if _content(word, stop, code)]
        for _, sentence in sentences
    ]
    frequency = Counter(word for words in content for word in words)
    weights = [
        sum(frequency[word] for word in words) / math.sqrt(len(words)) if len(words) >= 2 else 0.0
        for words in content
    ]
    order = sorted(range(len(sentences)), key=lambda i: (-weights[i], i))
    chosen = sorted(order[:max_sentences])
    return Summary(
        sentences=tuple(
            SummarySentence(text=sentences[i][1], evidence_segments=(sentences[i][0],))
            for i in chosen
        ),
        method=SUMMARY_METHOD,
    )


def _score(probabilities: dict[str, float]) -> SentimentScore:
    """A score from label probabilities: the likeliest label, and polarity as
    P(positive) minus P(negative). Rounded so repeated runs serialise alike."""
    label = max(probabilities, key=probabilities.__getitem__)
    polarity = probabilities.get("positive", 0.0) - probabilities.get("negative", 0.0)
    return SentimentScore(
        label=SentimentLabel(label),
        polarity=round(min(max(polarity, -1.0), 1.0), 6),
        confidence=round(min(max(probabilities[label], 0.0), 1.0), 6),
    )


def _weighted_mean(rows: Sequence[tuple[dict[str, float], float]]) -> dict[str, float]:
    total = sum(weight for _, weight in rows)
    labels = rows[0][0].keys()
    return {label: sum(probs[label] * weight for probs, weight in rows) / total for label in labels}


def sentiment(text: str, language: str) -> SentimentScore:
    """Sentiment of one text with the installed sentiment model.

    Raises ProviderUnavailable, naming the fix, when the model extra or the
    model files are missing. There is no lexicon fallback: a guess in eleven
    languages would be a made-up score.
    """
    del language  # the registered model is multilingual
    model = sentiment_provider.load_sentiment()
    return _score(model.probabilities([strip_placeholders(text).strip()])[0])


def sentiment_result(
    segments: Sequence[tuple[int, str | None, str]], language: str
) -> SentimentResult:
    """Sentiment per segment, overall and per speaker.

    `segments` are (segment number, speaker, redacted text). Overall and
    per-speaker results average the segment probabilities weighted by text
    length, so a long complaint outweighs a short "thanks". Evidence is up to
    three segments that carry the overall label most strongly.
    """
    del language
    scored = [
        (number, speaker, cleaned)
        for number, speaker, text in segments
        if (cleaned := " ".join(strip_placeholders(text).split()))
    ]
    if not scored:
        raise ProviderUnavailable("nothing_to_score", "No segment has text to score.")
    model = sentiment_provider.load_sentiment()
    probabilities = model.probabilities([text for _, _, text in scored])
    weights = [float(min(len(text), _WEIGHT_CAP_CHARS)) for _, _, text in scored]
    overall = _score(_weighted_mean(list(zip(probabilities, weights, strict=True))))
    by_speaker: dict[str, list[tuple[dict[str, float], float]]] = {}
    for (_, speaker, _), probs, weight in zip(scored, probabilities, weights, strict=True):
        if speaker:
            by_speaker.setdefault(speaker, []).append((probs, weight))
    per_segment = [_score(probs) for probs in probabilities]
    supporting = sorted(
        (
            (-probs[overall.label.value], number)
            for (number, _, _), probs, score in zip(scored, probabilities, per_segment, strict=True)
            if score.label is overall.label
        )
    )[:_EVIDENCE_SEGMENTS]
    return SentimentResult(
        overall=overall,
        by_segment=tuple(
            SegmentSentiment(segment_index=number, sentiment=score)
            for (number, _, _), score in zip(scored, per_segment, strict=True)
        ),
        by_speaker={speaker: _score(_weighted_mean(rows)) for speaker, rows in by_speaker.items()},
        evidence_segments=tuple(sorted(number for _, number in supporting)),
    )


_WEIGHT_CAP_CHARS = 2000
_EVIDENCE_SEGMENTS = 3
