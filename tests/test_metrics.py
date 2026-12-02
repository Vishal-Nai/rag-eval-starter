import pytest

from metrics import (
    exact_match,
    hit_at_k,
    judge_correctness,
    judge_faithfulness,
    normalize,
    reciprocal_rank,
    token_f1,
)


def test_normalize_ignores_case_punctuation_and_articles():
    assert normalize("The Small Catechism.") == normalize("small catechism")


def test_exact_match_any_reference():
    assert exact_match("CBS", ["NBC", "cbs"]) == 1.0
    assert exact_match("15", ["fifteen"]) == 0.0  # known blind spot; the LLM judge covers it


def test_token_f1_gives_partial_credit():
    assert token_f1("steam turbines", ["steam turbine"]) == pytest.approx(0.5)
    assert token_f1("Denver Broncos", ["Denver Broncos"]) == 1.0
    assert token_f1("Paris", ["London"]) == 0.0


def test_hit_at_k_and_reciprocal_rank():
    assert hit_at_k([5, 7, 9], 7) == 1.0
    assert hit_at_k([5, 7, 9], 1) == 0.0
    assert reciprocal_rank([5, 7, 9], 5) == 1.0
    assert reciprocal_rank([5, 7, 9], 9) == pytest.approx(1 / 3)
    assert reciprocal_rank([5, 7, 9], 1) == 0.0


def test_abstaining_is_faithful_but_not_correct():
    # Handled without calling the judge model.
    assert judge_faithfulness("q", "context", "I don't know.") == 1.0
    assert judge_correctness("q", "I don't know", ["CBS"]) == 0.0
