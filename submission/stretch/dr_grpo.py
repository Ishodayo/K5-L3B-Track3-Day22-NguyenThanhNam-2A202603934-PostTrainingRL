"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai nguồn thiên lệch của GRPO:
1. Không chia advantage cho std của nhóm (tránh tăng trọng số nhóm có std nhỏ,
   tức bài quá dễ hoặc quá khó): dùng group_advantages(..., scale="none").
2. Không chia loss cho độ dài từng completion: tổng loss token được giữ chia cho
   một hằng số (số completion × max_len), nên completion dài sai không bị "pha loãng".
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards, G):
    return group_advantages(rewards, G, scale="none")


def dr_grpo_loss(per_token, mask, max_len):
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng")
    total = 0.0
    for losses, bits in zip(per_token, mask):
        if len(losses) != len(bits):
            raise ValueError("Hàng per_token và mask phải cùng độ dài")
        for value, bit in zip(losses, bits):
            if bit not in (0, 1) or isinstance(bit, bool) or not math.isfinite(value):
                raise ValueError("Dữ liệu sai")
            total += value * bit
    return total / (len(per_token) * max_len) if per_token else 0.0
