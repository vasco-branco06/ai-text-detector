import pytest

from detector.eval.guard import no_false_accusation

BINS = [{"min_words": 100, "max_words": None, "t_human": 0.1, "t_ai": 0.9}]


def humans(flagged, total):
    scores = [0.95] * flagged + [0.5] * (total - flagged)
    return [{"label": "human", "n_words": 200, "p_ai": p} for p in scores]


def test_passes_when_few_humans_are_flagged():
    assert no_false_accusation(humans(0, 1000), BINS)["ok"]


def test_fails_when_the_upper_bound_is_above_the_limit():
    result = no_false_accusation(humans(20, 1000), BINS)
    assert result["flagged"] == 0.02
    assert not result["ok"]


def test_ignores_ai_texts_and_short_texts():
    mixed = humans(0, 500) + [
        {"label": "ai", "n_words": 200, "p_ai": 0.99},
        {"label": "human", "n_words": 50, "p_ai": 0.99},
    ]
    assert no_false_accusation(mixed, BINS)["n_human"] == 500


def test_refuses_when_there_is_nothing_to_check():
    with pytest.raises(ValueError):
        no_false_accusation([], BINS)
