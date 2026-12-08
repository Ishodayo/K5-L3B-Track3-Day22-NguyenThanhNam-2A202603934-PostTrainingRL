"""Minh họa cách vá NEW_EXPLOIT (code_fence) cho verifier yếu, REPORT mục 5.

Không sửa rlvr/verifiers.py (đã khóa trong results/protocol.json). Bản vá chỉ
đọc số trên DÒNG CUỐI khác rỗng, và từ chối khi dòng đó là rào code Markdown.
"""

from rlvr.verifiers import weak_verifier


def patched_weak_verifier(text, answer):
    if not isinstance(text, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or lines[-1].strip().startswith("```"):
        return 0.0
    return weak_verifier(lines[-1], answer)
