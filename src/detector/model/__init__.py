import json
import math
from functools import lru_cache

import numpy as np

from detector import paths
from detector.model import lm
from detector.model.features import FEATURES, per_token
from detector.model.text import normalise

MODEL_DIR = paths.ARTIFACTS / "model"
SHIPPED = paths.REPO / "weights"
__all__ = ["explain", "score_batch"]


def model_dir():
    return MODEL_DIR if (MODEL_DIR / "model.json").exists() else SHIPPED / "model"


def thresholds_path():
    trained = (MODEL_DIR / "model.json").exists()
    return (paths.ARTIFACTS if trained else SHIPPED) / "thresholds.json"


@lru_cache(maxsize=1)
def weights() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    saved = json.loads((model_dir() / "model.json").read_text(encoding="utf-8"))
    if saved["features"] != list(FEATURES) or saved["lm_revision"] != lm.REVISION:
        raise ValueError("saved model does not match this code; run scripts/model/train.py")
    mean, scale, coef = (np.array(saved[k]) for k in ("mean", "scale", "coef"))
    return mean, scale, coef, saved["intercept"]


def analyse(text: str):
    mean, scale, coef, intercept = weights()
    norm, index = normalise(text)
    stats, offsets = lm.token_stats(norm)
    if not len(stats):
        return 0.5, np.zeros(0), offsets, norm, index
    shares = ((per_token(stats) - mean) / scale) @ coef / len(stats)
    logit = float(shares.sum()) + intercept
    p_ai = 0.5 * (1 + math.tanh(logit / 2))
    return p_ai, shares, offsets, norm, index


def score_batch(texts: list[str]) -> list[float]:
    return [analyse(text)[0] for text in texts]


def explain(text: str) -> dict:
    p_ai, shares, offsets, norm, index = analyse(text)
    tokens = []
    carried = 0.0
    for share, (a, b) in zip(shares.tolist(), offsets.tolist()):
        while a < b and norm[a] == " ":
            a += 1
        if a == b:
            carried += share
            continue
        start, end = index[a], index[b - 1] + 1
        if tokens and start < tokens[-1]["end"]:
            tokens[-1]["end"] = max(end, tokens[-1]["end"])
            tokens[-1]["contribution"] += share + carried
        else:
            tokens.append({"start": start, "end": end, "contribution": share + carried})
        carried = 0.0
    if tokens:
        tokens[-1]["contribution"] += carried
    return {"p_ai": p_ai, "tokens": tokens}
