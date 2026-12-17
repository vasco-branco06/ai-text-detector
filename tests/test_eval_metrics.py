import pytest

from detector.eval.calibrate import NEVER_AI, NEVER_HUMAN, calibrate, min_human_n
from detector.eval.metrics import gallery, slices, summarize, tpr_at_fpr, wilson
from detector.verdict import verdict

BINS = [{"min_words": 100, "max_words": None, "t_human": 0.2, "t_ai": 0.9}]


def rec(label, p_ai, n_words=150, i=0, **extra):
    return {"id": f"{label}-{i}", "label": label, "p_ai": p_ai, "n_words": n_words, **extra}


def many(label, n, n_words=150, shift=0.0):
    return [rec(label, shift + 0.5 * i / n, n_words, i) for i in range(n)]


def test_wilson():
    low, high = wilson(2, 100)
    assert low == pytest.approx(0.0055, abs=1e-4)
    assert high == pytest.approx(0.0700, abs=1e-4)
    assert wilson(0, 0) is None


def test_summary_counts_and_excludes_short():
    records = [
        rec("human", 0.95),
        rec("human", 0.5),
        rec("human", 0.1),
        rec("human", 0.99, 50),
        rec("ai", 0.95),
        rec("ai", 0.1),
    ]
    m = summarize(records, BINS, 0.02)
    assert m["n_human"] == 3
    assert m["n_too_short"] == 1
    assert m["human_flagged_as_ai"] == pytest.approx(1 / 3)
    assert m["ai_caught"] == 0.5
    assert m["ai_called_human"] == 0.5
    assert m["unsure_rate"] == pytest.approx(1 / 5)


def test_tpr_at_fpr():
    records = many("human", 100) + [rec("ai", 0.9), rec("ai", 0.01)]
    assert tpr_at_fpr(records, 0.02) == 0.5


def test_slices_and_gallery():
    records = [
        rec("human", 0.3, source="ellipse", domain="essay", generator=None),
        rec("human", 0.95, i=1, source="c4", domain="web", generator=None),
        rec("ai", 0.95, 500, source="raid", domain="web", generator="g1"),
    ]
    s = slices(records, BINS, 0.02)
    assert set(s["source"]) == {"c4", "ellipse", "raid"}
    assert set(s["generator"]) == {"g1"}
    assert set(s["length"]) == {"100-199", "400+"}
    assert [e["id"] for e in gallery(records, BINS)] == ["human-1", "human-0"]


def test_min_n():
    need = min_human_n(0.02)
    assert need == 189
    assert wilson(0, need)[1] <= 0.02 < wilson(0, need - 1)[1]


def test_calibrated_thresholds_respect_target():
    records = many("human", 400) + many("ai", 400, shift=0.5)
    bins, info = calibrate(records, 0.02)
    assert len(bins) == 1
    assert (bins[0]["min_words"], bins[0]["max_words"]) == (100, None)
    calls = [verdict(r["p_ai"], 150, bins) for r in records if r["label"] == "human"]
    assert calls.count("likely_ai") == 2
    assert wilson(2, 400)[1] <= 0.02 < wilson(3, 400)[1]
    calls = [verdict(r["p_ai"], 150, bins) for r in records if r["label"] == "ai"]
    assert calls.count("likely_human") <= 8
    assert info[0]["can_say_ai"] and info[0]["can_say_human"]


def test_ties_never_exceed_target():
    records = [rec("human", 0.7, i=i) for i in range(200)]
    bins, _ = calibrate(records, 0.02)
    assert verdict(0.7, 150, bins) != "likely_ai"


def test_sparse_long_bin_merges_into_previous():
    records = many("human", 200) + many("human", 200, 250) + many("human", 5, 900)
    bins, _ = calibrate(records, 0.02)
    assert [(b["min_words"], b["max_words"]) for b in bins] == [(100, 199), (200, None)]


def test_too_few_samples_stays_unsure():
    bins, info = calibrate(many("human", 50) + many("ai", 50), 0.02)
    assert bins == [{"min_words": 100, "max_words": None, "t_human": NEVER_HUMAN, "t_ai": NEVER_AI}]
    assert verdict(1.0, 150, bins) == verdict(0.0, 150, bins) == "unsure"
    assert not info[0]["can_say_ai"]
