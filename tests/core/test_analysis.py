"""Offline analysis stages: stopwords, keyphrases, summaries, telecom terms, sentiment."""

import pytest

from nlp_ta.analysis import keyphrases, sentiment, summarise
from nlp_ta.domain import has_lexicon, telecom_mentions
from nlp_ta.errors import ProviderUnavailable
from nlp_ta.stopwords import stopwords

# Stopwords -----------------------------------------------------------------


def test_domain_terms_are_never_stopwords():
    # The generic English list treats "bill" as a stopword; telecom analysis
    # cannot, so lexicon terms are removed from every list.
    assert "bill" not in stopwords("en")
    assert {"the", "and", "of"} <= stopwords("en")


def test_words_inside_multi_word_terms_stay_stopwords():
    # "plan de datos" is a Spanish term; "de" must remain a stopword.
    assert "de" in stopwords("es")
    assert "factura" not in stopwords("es")


def test_unknown_languages_have_no_stopwords():
    assert stopwords("und") == frozenset()


# Keyphrases ----------------------------------------------------------------


def test_keyphrases_rank_repeated_content_first_and_score_from_zero_to_one():
    text = (
        "The router keeps dropping the connection. I restarted the router twice. "
        "The connection is still unstable and the router lights blink."
    )
    phrases = keyphrases(text, "en")
    assert phrases[0].text == "router"
    assert all(0.0 < phrase.score <= 1.0 for phrase in phrases)
    assert phrases[0].score == 1.0
    words = {word for phrase in phrases for word in phrase.text.split()}
    assert not words & {"the", "and", "is", "i"}


def test_keyphrases_skip_numbers_and_single_letters():
    phrases = [p.text for p in keyphrases("Plan 2 costs 40 a month, plan B costs more.", "en")]
    assert {"costs", "month"} <= set(phrases)
    assert all(not word.isdigit() and len(word) > 1 for p in phrases for word in p.split())


def test_alphanumeric_telecom_terms_are_keyphrases():
    phrases = [p.text for p in keyphrases("My 4G signal drops and 5G is missing. 4G again.", "en")]
    assert "4g" in phrases and "5g" in phrases


def test_odd_length_han_runs_keep_every_character():
    from nlp_ta.analysis import _chinese_pieces

    assert "".join(_chinese_pieces("中华人民共和国", frozenset())) == "中华人民共和国"
    assert all(len(piece) >= 2 for piece in _chinese_pieces("中华人民共和国", frozenset()))


def test_keyphrases_are_capped_and_deterministic():
    letters = "abcdefghijklmnopqrstuvwxyz"
    text = " ".join(f"word{letters[i % 26]}{letters[i // 26]} filler." for i in range(30))
    first, second = keyphrases(text, "en"), keyphrases(text, "en")
    assert first == second
    assert len(first) == 10


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        (
            "インターネットが繋がりません。インターネットの料金を返してください。",
            "ja",
            "インターネット",
        ),
        ("我的网络从昨天开始就不能用了。网络很慢。", "zh", "网络"),
    ],
)
def test_keyphrases_for_chinese_and_japanese(text, language, expected):
    phrases = keyphrases(text, language)
    assert phrases and phrases[0].text == expected


def test_keyphrases_of_empty_text_are_empty():
    assert keyphrases("", "en") == []


# Summaries -----------------------------------------------------------------

SEGMENTS = [
    (0, "Hello, thanks for calling."),
    (1, "My internet has been down since Monday and the router shows a red light."),
    (2, "I see. Is the router plugged in?"),
    (3, "Yes. The internet outage is costing me work, and I want a refund on my bill."),
    (4, "Okay."),
]


def test_summary_picks_the_most_informative_sentences_in_order():
    summary = summarise(SEGMENTS, "en", 2)
    assert [s.evidence_segments for s in summary.sentences] == [(1,), (3,)]
    assert summary.sentences[0].text.startswith("My internet has been down")
    assert summary.method == "extractive-frequency"


def test_summary_never_exceeds_the_requested_length_or_the_available_sentences():
    assert len(summarise(SEGMENTS, "en", 10).sentences) <= 7
    assert len(summarise([(0, "One sentence only here.")], "en", 3).sentences) == 1


def test_summary_of_nothing_is_none():
    assert summarise([], "en", 3) is None


def test_summary_works_without_spaces():
    segments = [
        (0, "インターネットが繋がりません。"),
        (1, "料金を返してください。インターネットは大事です。"),
    ]
    summary = summarise(segments, "ja", 1)
    assert len(summary.sentences) == 1


# Telecom terms -------------------------------------------------------------


def test_telecom_terms_are_counted_with_categories_and_longest_match():
    text = "My SIM card stopped working, the bill doubled, and roaming charges, bills and a sim-card swap."
    mentions = {(m.term, m.category): m.count for m in telecom_mentions(text, "en")}
    assert mentions == {
        ("sim card", "device"): 2,
        ("bill", "billing"): 1,
        ("bills", "billing"): 1,
        ("roaming", "network"): 1,
    }


def test_telecom_terms_in_spanish_match_accented_words():
    mentions = {m.term for m in telecom_mentions("La facturación y la cobertura fallan.", "es")}
    assert mentions == {"facturación", "cobertura"}


def test_placeholders_never_count_as_terms():
    assert telecom_mentions("Call [PHONE] about it", "en") == []


def test_languages_without_a_lexicon_are_reported():
    assert has_lexicon("en") and has_lexicon("pt-BR")
    assert not has_lexicon("ja")
    with pytest.raises(ProviderUnavailable):
        telecom_mentions("text", "ja")


# Sentiment -----------------------------------------------------------------


def test_sentiment_without_the_model_says_so_instead_of_guessing(tmp_path, monkeypatch):
    from nlp_ta.providers.sentiment import load_sentiment

    monkeypatch.setenv("NLP_TA_MODEL_DIR", str(tmp_path))
    load_sentiment.cache_clear()
    with pytest.raises(ProviderUnavailable) as caught:
        sentiment("The service is terrible.", "en")
    assert caught.value.code in {"models_extra_missing", "model_not_downloaded"}
