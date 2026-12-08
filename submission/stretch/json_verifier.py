"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một object JSON
có đúng một khóa "net_quantity", giá trị là số nguyên JSON (không phải bool,
không phải số thực, không phải chuỗi). Khóa trùng, NaN/Infinity, JSON sai
cú pháp hoặc completion bị cắt đều nhận 0.0.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey(f"Khóa trùng: {keys}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số không hợp lệ: {name}")


def parse_net_quantity(text):
    """Trả int net_quantity hoặc None nếu vi phạm hợp đồng."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant)
    except ValueError:  # gồm JSONDecodeError và khóa trùng
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text, answer, truncated=False):
    """1.0 nếu JSON đúng hợp đồng, không bị cắt và net_quantity bằng answer."""
    if not isinstance(answer, str) or not _CANONICAL_INT.fullmatch(answer):
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
