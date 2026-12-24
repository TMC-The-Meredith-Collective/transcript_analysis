"""Redaction of names and postal addresses (phase 2b.2).

Model spans come from the entity provider; here they are given directly, so
these tests need no model. The Japanese and Chinese addresses below were
written for these tests and are not the ones in the model comparison's probe
set, so the rule-based patterns are not tuned on that set.
"""

import pytest

from nlp_ta.redact import (
    PlaceholderNumbers,
    Span,
    cjk_addresses,
    join_address_spans,
    redact_spans,
)

# --- rule-based Japanese and Chinese postal addresses ----------------------

JAPANESE_ADDRESSES = [
    "北海道札幌市中央区北1条西2丁目1番地",
    "愛知県名古屋市中村区名駅1丁目1番4号",
    "東京都千代田区丸の内1丁目9番2号",
    "沖縄県那覇市泉崎1丁目2番2号",
    "兵庫県神戸市中央区加納町6丁目5番1号",
    "大阪府堺市堺区南瓦町3-1",
    "横浜市中区本町6丁目50番地10",
    "静岡県浜松市中央区元城町１０３番地の２",
]

CHINESE_ADDRESSES = [
    "北京市海淀区中关村大街27号",
    "江苏省南京市鼓楼区中山路321号",
    "广州市天河区天河路385号",
    "重庆市渝中区民族路188号",
    "新疆维吾尔自治区乌鲁木齐市天山区解放北路1号",
    "湖北省武汉市武昌区中南路99号",
    "浙江省宁波市海曙区中山西路二段12号",
    "天津市和平区南京路219号3单元502室",
]


def _found(text):
    return [text[s.start : s.end] for s in cjk_addresses(text)]


@pytest.mark.parametrize("address", JAPANESE_ADDRESSES)
@pytest.mark.parametrize(
    "frame",
    ["{}", "住所は{}です。", "荷物を{}に送ってください。", "新住所{}へ引っ越しました。"],
)
def test_japanese_postal_addresses_are_found_whole(address, frame):
    assert _found(frame.format(address)) == [address]


@pytest.mark.parametrize("address", CHINESE_ADDRESSES)
@pytest.mark.parametrize("frame", ["{}", "我住在{}。", "请把发票寄到{},谢谢。", "地址是{}"])
def test_chinese_postal_addresses_are_found_whole(address, frame):
    assert _found(frame.format(address)) == [address]


@pytest.mark.parametrize(
    "text",
    [
        "東京都に住んでいます。",  # a prefecture alone is not an address
        "3番の窓口でお待ちください。",
        "名古屋のお店で買いました。",
        "第2丁目という名前の店",
        "我住在北京。",
        "请到3号窗口办理。",
        "人民路很堵。",
        "上海市的天气很好。",
        "The order number is 12-34.",
    ],
)
def test_text_without_a_postal_address_has_none(text):
    assert _found(text) == []


# --- joining neighbouring address pieces -----------------------------------


def test_address_pieces_separated_by_punctuation_or_spaces_are_joined():
    text = "Send it to Rua Augusta 120, 1100-053 Lisboa please"
    a = text.index("Rua")
    b = text.index("1100")
    pieces = [Span(a, text.index(","), "address"), Span(b, text.index(" please"), "address")]
    assert join_address_spans(text, pieces) == [Span(a, text.index(" please"), "address")]


def test_address_pieces_separated_by_words_stay_apart():
    text = "12 Elm Street and also 9 Oak Road"
    pieces = [Span(0, 13, "address"), Span(23, 32, "address")]
    assert join_address_spans(text, pieces) == pieces


def test_more_than_three_gap_characters_keep_pieces_apart():
    text = "12 Elm Street, -- 9 Oak Road"
    pieces = [Span(0, 13, "address"), Span(18, 28, "address")]
    assert join_address_spans(text, pieces) == pieces


def test_overlapping_address_pieces_merge():
    text = "77 Harbour Road, Bristol BS1 5TY"
    pieces = [Span(0, 15, "address"), Span(3, 24, "address"), Span(25, 32, "address")]
    assert join_address_spans(text, pieces) == [Span(0, 32, "address")]


# --- numbered placeholders -------------------------------------------------


def test_the_same_name_gets_the_same_number_and_other_names_the_next():
    numbers = PlaceholderNumbers()
    assert numbers.label("name", "Maria Fernandez") == "[NAME 1]"
    assert numbers.label("name", "maria  fernandez") == "[NAME 1]"
    assert numbers.label("name", "David Okafor") == "[NAME 2]"
    assert numbers.label("address", "12 Elm Street") == "[ADDRESS 1]"


def test_placeholders_skip_labels_already_in_the_transcript():
    numbers = PlaceholderNumbers(reserved={"[NAME 1]", "[NAME 2]"})
    assert numbers.label("name", "Maria") == "[NAME 3]"


# --- combining model spans with formatted identifiers ----------------------


def test_names_and_addresses_are_replaced_with_numbered_placeholders():
    text = "I am Maria Fernandez, I live at 12 Elm Street. Maria Fernandez again."
    spans = [
        Span(5, 20, "name"),
        Span(32, 45, "address"),
        Span(text.rindex("Maria"), text.rindex(" again"), "name"),
    ]
    out, counts, placed = redact_spans(text, "en", spans, PlaceholderNumbers())
    assert out == "I am [NAME 1], I live at [ADDRESS 1]. [NAME 1] again."
    assert counts == {"name": 2, "address": 1}
    assert [(kind, out[s:e]) for kind, s, e in placed] == [
        ("name", "[NAME 1]"),
        ("address", "[ADDRESS 1]"),
        ("name", "[NAME 1]"),
    ]


def test_formatted_identifiers_win_and_the_rest_of_an_overlapping_span_is_still_hidden():
    # The model calls the whole line an address; the phone number inside it
    # keeps its own placeholder and both address pieces are still redacted.
    text = "Write to 12 Elm Street +1 202-555-0143 Springfield"
    spans = [Span(9, len(text), "address")]
    out, counts, _ = redact_spans(text, "en", spans, PlaceholderNumbers())
    assert "Elm" not in out and "Springfield" not in out and "555" not in out
    assert "[PHONE]" in out
    assert counts["phone"] == 1 and counts["address"] == 2


def test_a_name_inside_an_address_is_hidden_as_part_of_the_address():
    text = "Calle de Federico García Lorca 5, Granada"
    spans = [Span(0, len(text), "address"), Span(9, 30, "name")]
    out, counts, _ = redact_spans(text, "es", spans, PlaceholderNumbers())
    assert out == "[ADDRESS 1]"
    assert counts == {"address": 1}


def test_without_model_spans_only_formatted_identifiers_are_redacted():
    text = "Maria at maria@example.com"
    out, counts, placed = redact_spans(text, "en", [], PlaceholderNumbers())
    assert out == "Maria at [EMAIL]"
    assert counts == {"email": 1}
    assert placed == []
