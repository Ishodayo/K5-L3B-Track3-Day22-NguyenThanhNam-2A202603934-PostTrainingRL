"""Ví dụ tính tay cho Dr. GRPO, so với GRPO và DAPO ở CP2."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss


def test_advantage_hand_example():
    # Nhóm [1, 0, 0, 1]: mean 0.5. Dr. GRPO chỉ trừ mean -> ±0.5.
    # GRPO chia thêm std mẫu sqrt(1/3) ≈ 0.577 (+eps) -> ±0.866.
    values, frac = dr_grpo_advantages([1, 0, 0, 1], 4)
    assert values == [0.5, -0.5, -0.5, 0.5] and frac == 0.0
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.8659, abs=1e-4)


def test_loss_hand_example():
    # Hai completion: [-1] và [1, 1, 1], mask toàn 1, max_len = 4.
    # GRPO: mean(-1, 1) = 0.0.  DAPO: (-1 + 3) / 4 token = 0.5.
    # Dr. GRPO: (-1 + 3) / (2 completion × 4) = 0.25.
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss(tokens, mask, 4) == 0.25


def test_loss_ignores_masked_tokens():
    assert dr_grpo_loss([[2, 100]], [[1, 0]], 2) == 1.0


def test_bad_max_len():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[1]], 0)
