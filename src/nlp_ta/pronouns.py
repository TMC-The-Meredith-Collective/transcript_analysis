"""Personal pronouns that the entity models tag as names (decision 0003).

At the redaction threshold the models call "I", "Ich" or "私" a person. A
"name" span is dropped only when the whole span, ignoring case and edge
punctuation, is one of these words in the detected language. Address spans
are never filtered.

The lists are short on purpose: personal pronouns and a few indefinites
("nobody"). They leave out every word that is also a common given name,
such as Spanish "ella" (Ella) and Portuguese "ela" (Ela), so those pronouns
stay over-redacted rather than risk leaving a name visible.
"""

from __future__ import annotations

from nlp_ta.languages import primary_subtag

_LISTS = {
    "en": "i me you he him she her we us they them myself yourself himself herself "
    "ourselves themselves nobody",
    "es": "yo me mí tú te ti usted ustedes él nosotros nosotras ellos ellas le les se nadie",
    "fr": "je me moi tu te toi il elle on nous vous ils elles lui eux se personne",
    "de": "ich mich mir du dich dir er ihn ihm sie ihr ihnen wir uns euch es sich niemand",
    "pt": "eu me mim tu te ti você vocês ele nós eles elas lhe se ninguém",
    "it": "io me mi tu te ti lei lui noi voi loro si nessuno",
    "ja": "私 わたし わたくし 僕 俺 あなた 彼 彼女 私たち 誰も",
    "zh": "我 你 您 他 她 我们 你们 他们 她们 咱们",
    "ru": "я меня мне мной ты тебя тебе вы вас вам он его ему она её ей мы нас нам они их им никто",
    "ar": "أنا أنت أنتم هو هي نحن هم أحد",
    "hi": "मैं मैंने मुझे मुझको हम हमें आप आपको तुम वह वे यह",
}
PRONOUNS: dict[str, frozenset[str]] = {
    language: frozenset(words.split()) for language, words in _LISTS.items()
}

_EDGE = " \t\r\n.,;:!?、。,!?।؟\"'()"


def is_pronoun(value: str, language: str) -> bool:
    """Whether the whole span is a personal pronoun in the detected language."""
    return value.strip(_EDGE).casefold() in PRONOUNS.get(primary_subtag(language), frozenset())
