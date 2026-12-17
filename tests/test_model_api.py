import json
import math

import numpy as np
import pytest

from detector import model
from detector.model import lm
from detector.model.features import FEATURES, per_token
from detector.model.text import normalise


def fake_stats(text):
    offsets, start = [], 0
    for end in range(1, len(text) + 1):
        if end == len(text) or text[end] == " ":
            offsets.append((start, end))
            start = end
    rank = np.arange(len(offsets), dtype=float)
    stats = np.column_stack([-rank - 1, rank, rank + 2, rank + 1, -rank - 0.5, rank + 3])
    return stats, np.array(offsets, dtype=np.int64).reshape(-1, 2)


@pytest.fixture(autouse=True)
def fake_model(tmp_path, monkeypatch):
    n = len(FEATURES)
    saved = {
        "features": list(FEATURES),
        "lm_revision": lm.REVISION,
        "mean": [0.1] * n,
        "scale": [2.0] * n,
        "coef": [0.05 * (-1) ** i for i in range(n)],
        "intercept": 0.3,
    }
    (tmp_path / "model.json").write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(model, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(lm, "token_stats", fake_stats)
    model.weights.cache_clear()
    yield
    model.weights.cache_clear()


def test_formatting_is_removed_and_offsets_point_into_the_original():
    text = "Title: **A**  “tea”\n\n- one…  "
    norm, index = normalise(text)
    assert norm == 'A "tea" one...'
    assert len(index) == len(norm)
    assert text[index[0]] == "A"
    assert text[index[norm.index("one")] :].startswith("one")


def test_newlines_and_markdown_do_not_change_the_score():
    plain, styled = model.score_batch(["red green blue", "**red**\n\ngreen\n- blue\n"])
    assert plain == styled


def test_contributions_add_up_to_the_log_odds():
    text = "## Head\n\nsome  words here, and more\n"
    result = model.explain(text)
    logit = math.log(result["p_ai"] / (1 - result["p_ai"]))
    assert sum(t["contribution"] for t in result["tokens"]) + 0.3 == pytest.approx(logit)
    assert result["p_ai"] == model.score_batch([text])[0]
    ends = 0
    for token in result["tokens"]:
        assert ends <= token["start"] < token["end"] <= len(text)
        assert not text[token["start"]].isspace()
        ends = token["end"]


def test_a_fresh_clone_uses_the_shipped_weights_and_thresholds(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MODEL_DIR", tmp_path / "not-trained")
    assert (model.model_dir() / "model.json").exists()
    assert model.thresholds_path() == model.SHIPPED / "thresholds.json"
    assert model.thresholds_path().exists()


def test_empty_text_is_neutral():
    assert model.explain(" \n ") == {"p_ai": 0.5, "tokens": []}
    assert model.score_batch([]) == []


def test_per_token_columns_match_names():
    assert per_token(np.ones((3, 6))).shape == (3, len(FEATURES))


def test_spread_features_are_the_real_spread_and_discrepancy():
    stats = np.random.default_rng(0).uniform(0.1, 5.0, (20, 6))
    stats[:, [0, 4]] *= -1
    values = dict(zip(FEATURES, per_token(stats).mean(0)))
    logprob, rank, entropy, variance, chat_logprob, cross = stats.T
    assert values["logprob_std"] == pytest.approx(logprob.std())
    assert values["log_rank_std"] == pytest.approx(np.log1p(rank).std())
    assert values["entropy_std"] == pytest.approx(entropy.std())
    ratio = (logprob + entropy).mean() / np.sqrt(variance.mean())
    assert values["discrepancy"] == pytest.approx(ratio)
    assert values["perplexity_ratio"] == pytest.approx(-logprob.mean() / cross.mean())
    assert values["chat_perplexity_ratio"] == pytest.approx(-chat_logprob.mean() / cross.mean())
    assert values["chat_gain_std"] == pytest.approx((chat_logprob - logprob).std())
