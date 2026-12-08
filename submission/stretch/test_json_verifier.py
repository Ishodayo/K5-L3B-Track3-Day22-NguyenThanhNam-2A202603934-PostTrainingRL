"""Chạy: python -m pytest submission/stretch -q (từ gốc repo)."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -12}\n', "-12"),
    ('{"net_quantity":0}', "0"),
])
def test_valid_json_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 1, "net_quantity": 135}',   # khóa trùng: json.loads mặc định giữ giá trị cuối
    '{"net_quantity": 135, "net_quantity": 135}',  # khóa trùng dù cùng giá trị
])
def test_duplicate_keys_rejected(text):
    assert verify_json(text, "135") == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),     # bool là int trong Python
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 135.0}',           # số thực
    '{"net_quantity": "135"}',           # chuỗi
    '{"net_quantity": NaN}',             # hằng số ngoài chuẩn JSON
    '{"net_quantity": 134}',             # sai giá trị
    '{"net_quantity": 135, "note": 1}',  # thừa khóa
    '[135]',                             # không phải object
    'Đáp số: {"net_quantity": 135}',     # có chữ ngoài JSON
    '{"net_quantity": 135',              # thiếu ngoặc
])
def test_wrong_values_rejected(text):
    assert verify_json(text, "135") == 0.0


def test_truncated_rejected():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0


def test_parse_returns_none_on_bad_input():
    assert parse_net_quantity(None) is None
    assert parse_net_quantity('{"net_quantity": 7}') == 7
