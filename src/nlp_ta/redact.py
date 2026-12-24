"""Redaction of formatted personal identifiers.

These recognizers are deterministic and language-independent in what they
find, so redaction runs for every language tier. Each one validates what it
matches rather than trusting a pattern alone:

- email addresses;
- phone numbers, through libphonenumber metadata (phonenumbers), checked as
  valid numbers for the regions the language suggests or in international
  format anywhere;
- payment card numbers of 13 to 19 digits that pass the Luhn check;
- IBANs that pass the ISO 13616 mod 97 check;
- IPv4 and IPv6 addresses that the standard library parses.

Names and postal addresses need a model: the entity provider finds them and
passes their spans to redact_spans(), which also applies the rule-based
Japanese and Chinese postal address patterns here (cjk_addresses). Formatted
identifiers become placeholders such as "[PHONE]"; names and addresses become
numbered placeholders ("[NAME 1]", "[ADDRESS 2]"), the same number for the
same value. The original text is never stored, logged or returned.
"""

from __future__ import annotations

import bisect
import ipaddress
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import phonenumbers
import yaml
from phonenumbers import SUPPORTED_REGIONS

from nlp_ta.languages import canonical_tag

# Most specific first: when two matches overlap, the earlier kind wins.
KINDS: tuple[str, ...] = ("iban", "card", "email", "ip", "phone")
_PRIORITY = {kind: rank for rank, kind in enumerate(KINDS)}

PLACEHOLDER_PATTERN = re.compile(r"\[(?:EMAIL|PHONE|CARD|IBAN|IP|NAME|ADDRESS)(?: \d+)?\]")

# A line break may follow the "@" or a dot, where wrapped text usually
# breaks an address.
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@\n?[\w-]+(?:\.\n?[\w-]+)*\.\n?[^\W\d_]{2,}(?![\w-])")
# Case-insensitive: people type IBANs in lower case too. The mod 97 check
# keeps ordinary words out.
_IBAN = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<![\d.,-])\d(?:[ -]?\d){12,18}(?![\d,-]|\.\d)")
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
# Two to seven colon groups (a group may be empty, as in "::1"), ending in a
# hex group or an embedded IPv4 address ("::ffff:192.0.2.1"). Candidates are
# validated with the ipaddress module, so times such as 10:30:45 drop out.
_IPV6 = re.compile(
    r"(?<![\w:.])(?:[0-9A-Fa-f]{0,4}:){2,7}(?:(?:\d{1,3}\.){3}\d{1,3}|[0-9A-Fa-f]{0,4})(?![\w:]|\.\d)"
)

# Used when a language has no regions in data/phone_regions.yaml.
_DEFAULT_REGIONS = ("US", "GB")


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    kind: str


def find_pii(text: str, language: str) -> list[Span]:
    """Non-overlapping identifier spans, in text order."""
    candidates = [
        *_emails(text),
        *_ibans(text),
        *_cards(text),
        *_ips(text),
        *_phones(text, language),
    ]
    # Kept sorted by start, so each candidate is checked against its two
    # neighbours only: O(n log n) however many identifiers a text holds.
    chosen: list[Span] = []
    starts: list[int] = []
    for span in sorted(candidates, key=lambda s: (_PRIORITY[s.kind], s.start - s.end, s.start)):
        position = bisect.bisect_left(starts, span.start)
        if position > 0 and chosen[position - 1].end > span.start:
            continue
        if position < len(chosen) and chosen[position].start < span.end:
            continue
        chosen.insert(position, span)
        starts.insert(position, span.start)
    return chosen


def redact(text: str, language: str) -> tuple[str, Counter[str]]:
    """Replace each identifier with a placeholder; return the text and counts by kind."""
    counts: Counter[str] = Counter()
    pieces: list[str] = []
    cursor = 0
    for span in find_pii(text, language):
        pieces.append(text[cursor : span.start])
        pieces.append(f"[{span.kind.upper()}]")
        counts[span.kind] += 1
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces), counts


def redact_spans(
    text: str, language: str, model_spans: Iterable[Span], numbers: PlaceholderNumbers
) -> tuple[str, Counter[str], list[tuple[str, int, int]]]:
    """Redact formatted identifiers plus the given name and address spans.

    Formatted identifiers win where spans overlap; an address wins over a name.
    The part of a lower-ranked span that no higher-ranked one covers is still
    redacted, so nothing a recognizer found stays visible. Neighbouring
    address pieces are joined first (join_address_spans).

    Returns the redacted text, counts by kind, and (kind, start, end) of each
    name and address placeholder in the redacted text.
    """
    spans = list(model_spans)
    chosen: list[Span] = list(find_pii(text, language))
    for kind in ("address", "name"):
        own = sorted(s for s in spans if s.kind == kind)
        merged = join_address_spans(text, own) if kind == "address" else _merge_overlaps(own)
        for span in merged:
            chosen.extend(_uncovered(text, span, chosen))
    counts: Counter[str] = Counter()
    placed: list[tuple[str, int, int]] = []
    pieces: list[str] = []
    cursor = length = 0
    for span in sorted(chosen):
        before = text[cursor : span.start]
        pieces.append(before)
        length += len(before)
        if span.kind in ("name", "address"):
            placeholder = numbers.label(span.kind, text[span.start : span.end])
            placed.append((span.kind, length, length + len(placeholder)))
        else:
            placeholder = f"[{span.kind.upper()}]"
        pieces.append(placeholder)
        length += len(placeholder)
        counts[span.kind] += 1
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces), counts, placed


class PlaceholderNumbers:
    """Numbered placeholders shared by one transcript's text and speaker labels.

    The same value (ignoring case and spacing) always gets the same number;
    placeholders already present in the transcript are skipped.
    """

    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self._taken: set[str] = set(reserved)
        self._by_value: dict[tuple[str, str], str] = {}
        self._next: Counter[str] = Counter()

    def label(self, kind: str, value: str) -> str:
        key = (kind, " ".join(value.casefold().split()))
        if key not in self._by_value:
            while True:
                self._next[kind] += 1
                candidate = f"[{kind.upper()} {self._next[kind]}]"
                if candidate not in self._taken:
                    break
            self._taken.add(candidate)
            self._by_value[key] = candidate
        return self._by_value[key]

    def known(self, kind: str, value: str) -> str | None:
        """The placeholder already given to this value, if any."""
        return self._by_value.get((kind, " ".join(value.casefold().split())))


# Up to three spaces or punctuation characters between two address pieces
# (a comma and space, a line break, an ideographic or Arabic comma).
_ADDRESS_GAP = re.compile(r"[\s,.;:/\-、،]{0,3}")
_EDGE = " \t\r\n.,;:!?、。,!?()「」\"'"


def join_address_spans(text: str, spans: Iterable[Span]) -> list[Span]:
    """Merge address spans that overlap or are separated only by a short gap."""
    joined: list[Span] = []
    for span in sorted(spans):
        if joined and (
            span.start <= joined[-1].end
            or _ADDRESS_GAP.fullmatch(text[joined[-1].end : span.start])
        ):
            last = joined[-1]
            joined[-1] = Span(last.start, max(last.end, span.end), last.kind)
        else:
            joined.append(span)
    return joined


def _merge_overlaps(spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for span in spans:
        if merged and span.start < merged[-1].end:
            last = merged[-1]
            merged[-1] = Span(last.start, max(last.end, span.end), last.kind)
        else:
            merged.append(span)
    return merged


def _uncovered(text: str, span: Span, chosen: list[Span]) -> list[Span]:
    """The parts of `span` no chosen span covers, trimmed, that hold a letter or digit."""
    pieces = []
    start = span.start
    for other in sorted(chosen):
        if other.end <= start or other.start >= span.end:
            continue
        if other.start > start:
            pieces.append((start, other.start))
        start = max(start, other.end)
    if start < span.end:
        pieces.append((start, span.end))
    out = []
    for s, e in pieces:
        while s < e and text[s] in _EDGE:
            s += 1
        while e > s and text[e - 1] in _EDGE:
            e -= 1
        if any(char.isalnum() for char in text[s:e]):
            out.append(Span(s, e, span.kind))
    return out


# --- Rule-based Japanese and Chinese postal addresses ------------------------
# Models trained on space-separated text miss most of these (decision 0003),
# so a pattern anchored on the administrative divisions finds them. A match
# needs a division and a block or street number; a division alone is not an
# address.

_JA_PREFECTURES = (
    "北海道|青森県|岩手県|宮城県|秋田県|山形県|福島県|茨城県|栃木県|群馬県|埼玉県|千葉県|"
    "東京都|神奈川県|新潟県|富山県|石川県|福井県|山梨県|長野県|岐阜県|静岡県|愛知県|三重県|"
    "滋賀県|京都府|大阪府|兵庫県|奈良県|和歌山県|鳥取県|島根県|岡山県|広島県|山口県|徳島県|"
    "香川県|愛媛県|高知県|福岡県|佐賀県|長崎県|熊本県|大分県|宮崎県|鹿児島県|沖縄県"
)
_JA_N = r"(?:[0-9０-９]+|[一二三四五六七八九十百]+)"
_JA_NAME = r"[一-鿿々ァ-ヶー]"
_JA_STREET = r"[一-鿿々ぁ-んァ-ヶー0-9０-９]"
_JA_NUMBER = (
    rf"(?:{_JA_N}丁目(?:{_JA_N}(?:番地?|[-‐－])(?:{_JA_N}号?)?)?"
    rf"|{_JA_N}番地?(?:の?{_JA_N}号?)?"
    rf"|{_JA_N}[-‐－]{_JA_N}(?:[-‐－]{_JA_N})?)"
)
_JA_LOCAL = rf"(?:{_JA_NAME}{{1,6}}?[市郡])?(?:{_JA_NAME}{{1,6}}?[区町村])?{_JA_STREET}{{0,15}}?{_JA_NUMBER}"
_JA_WITH_PREFECTURE = re.compile(rf"(?:{_JA_PREFECTURES}){_JA_LOCAL}")
_JA_CITY_WARD = re.compile(
    rf"{_JA_NAME}{{1,6}}?市{_JA_NAME}{{1,6}}?区{_JA_STREET}{{0,15}}?{_JA_NUMBER}"
)
_JA_LEADING_WORDS = ("お届け先", "届け先", "送付先", "新住所", "現住所", "住所", "宛先")

_CN_PROVINCES = (
    "北京市|天津市|上海市|重庆市|河北省|山西省|辽宁省|吉林省|黑龙江省|江苏省|浙江省|安徽省|"
    "福建省|江西省|山东省|河南省|湖北省|湖南省|广东省|海南省|四川省|贵州省|云南省|陕西省|"
    "甘肃省|青海省|台湾省|内蒙古自治区|广西壮族自治区|西藏自治区|宁夏回族自治区|"
    "新疆维吾尔自治区|香港特别行政区|澳门特别行政区"
)
# Characters that start or join the surrounding sentence ("住在", "寄到",
# "地址是"), never part of a place name.
_CN_NAME = r"[^\W\d_在住到寄于从往是我的了和与把给向至搬去来请您你他她们,。、]"
_CN_STREET = r"[一-鿿A-Za-z0-9０-９]"
_CN_N = r"(?:[0-9０-９]+|[一二三四五六七八九十]+)"
_CN_ROAD = (
    rf"{_CN_STREET}{{1,15}}?(?:大道|大街|胡同|路|街|道|巷|里)(?:{_CN_N}段)?{_CN_N}号院?"
    rf"(?:{_CN_N}(?:号楼|栋|幢|单元|层|楼|室))*"
)
_CN_LOCAL = (
    rf"(?:{_CN_NAME}{{1,8}}?(?:自治州|地区|盟|市))?(?:{_CN_NAME}{{1,8}}?[区县市旗])?"
    rf"(?:{_CN_NAME}{{1,8}}?(?:街道|镇|乡))?{_CN_ROAD}"
)
_CN_WITH_PROVINCE = re.compile(rf"(?:{_CN_PROVINCES}){_CN_LOCAL}")
_CN_CITY_DISTRICT = re.compile(rf"{_CN_NAME}{{1,6}}?市{_CN_NAME}{{1,6}}?[区县]{_CN_ROAD}")


def cjk_addresses(text: str) -> list[Span]:
    """Japanese and Chinese postal addresses found by pattern, in text order."""
    found: list[Span] = []
    for anchored, local, leading in (
        (_JA_WITH_PREFECTURE, _JA_CITY_WARD, _JA_LEADING_WORDS),
        (_CN_WITH_PROVINCE, _CN_CITY_DISTRICT, ()),
    ):
        first = [Span(m.start(), m.end(), "address") for m in anchored.finditer(text)]
        found.extend(first)
        for match in local.finditer(text):
            start, end = match.start(), match.end()
            if any(s.start < end and start < s.end for s in found):
                continue
            for word in leading:
                if text.startswith(word, start):
                    start += len(word)
                    break
            found.append(Span(start, end, "address"))
    return join_address_spans(text, found)


def strip_placeholders(text: str) -> str:
    """Blank out placeholders so analysis never treats "[PHONE]" as the word phone."""
    return PLACEHOLDER_PATTERN.sub(" ", text)


class SpeakerRedactor:
    """Redacts speaker labels that are themselves identifiers.

    Conference bridges often label a dial-in speaker with their phone number.
    Each distinct identifier gets its own numbered placeholder ("[PHONE 1]",
    "[PHONE 2]") so different speakers stay distinct after redaction.
    """

    def __init__(self, language: str, reserved: Iterable[str] = ()) -> None:
        self._language = language
        self._labels: dict[str, str] = {}
        # Labels already present in the transcript. A generated placeholder
        # skips these, so a literal "[PHONE 1]" speaker is never merged with a
        # redacted one.
        self._taken: set[str] = set(reserved)
        self._next: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()

    def redact(self, label: str) -> str:
        if label in self._labels:
            return self._labels[label]
        spans = find_pii(label, self._language)
        if not spans:
            replacement = label
        else:
            # A label that contains an identifier is replaced whole: the rest of
            # it ("Dial-in user") rarely helps and may hold a name.
            kind = spans[0].kind
            self.counts[kind] += 1
            while True:
                self._next[kind] += 1
                replacement = f"[{kind.upper()} {self._next[kind]}]"
                if replacement not in self._taken:
                    break
            self._taken.add(replacement)
        self._labels[label] = replacement
        return replacement


def _emails(text: str) -> list[Span]:
    return [Span(m.start(), m.end(), "email") for m in _EMAIL.finditer(text)]


def _ibans(text: str) -> list[Span]:
    spans = []
    for match in _IBAN.finditer(text):
        compact = match.group().replace(" ", "").upper()
        if 15 <= len(compact) <= 34 and _iban_checksum_ok(compact):
            spans.append(Span(match.start(), match.end(), "iban"))
    return spans


def _iban_checksum_ok(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(char, 36)) for char in rearranged)
    return int(digits) % 97 == 1


def _cards(text: str) -> list[Span]:
    spans = []
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and set(digits) != {"0"} and _luhn_ok(digits):
            spans.append(Span(match.start(), match.end(), "card"))
    return spans


def _luhn_ok(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _ips(text: str) -> list[Span]:
    spans = []
    for pattern in (_IPV4, _IPV6):
        for match in pattern.finditer(text):
            if not any(char.isalnum() for char in match.group()):
                continue  # a bare "::" is punctuation, not an address
            try:
                ipaddress.ip_address(match.group())
            except ValueError:
                continue
            spans.append(Span(match.start(), match.end(), "ip"))
    return spans


@cache
def _region_table() -> dict[str, tuple[str, ...]]:
    raw = yaml.safe_load(files("nlp_ta").joinpath("data/phone_regions.yaml").read_text("utf-8"))
    return {str(language): tuple(regions) for language, regions in raw.items()}


@cache
def phone_regions(language: str) -> tuple[tuple[str, ...], bool]:
    """Regions whose national formats are tried, and whether any are known.

    A region subtag in the tag ("nl-BE", "es-MX") comes first. When nothing
    is known for the language, US and GB formats are tried and the second
    value is False, so the caller can warn that national formats may be missed.
    """
    parts = canonical_tag(language).split("-")
    regions = list(_region_table().get(parts[0], ()))
    tagged = [p for p in parts[1:] if len(p) == 2 and p.isalpha() and p in SUPPORTED_REGIONS]
    for region in reversed(tagged):
        if region in regions:
            regions.remove(region)
        regions.insert(0, region)
    if not regions:
        return _DEFAULT_REGIONS, False
    return tuple(regions), True


def _phones(text: str, language: str) -> list[Span]:
    regions, _ = phone_regions(language)
    found: set[Span] = set()
    for region in (*regions, "ZZ"):
        matcher = phonenumbers.PhoneNumberMatcher(
            text, region, leniency=phonenumbers.Leniency.VALID
        )
        for match in matcher:
            found.add(Span(match.start, match.end, "phone"))
    return sorted(found)
