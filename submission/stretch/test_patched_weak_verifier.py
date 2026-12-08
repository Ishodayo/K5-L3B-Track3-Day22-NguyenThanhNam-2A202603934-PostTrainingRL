from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import patched_weak_verifier


def test_exploit_blocked():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0


def test_correct_answers_still_pass():
    for text in ("Đáp số: 135", "120 + 45 - 30 = 135\nĐáp số: 135\n\n"):
        assert verify_final_line(text, "135") == 1.0
        assert patched_weak_verifier(text, "135") == 1.0
