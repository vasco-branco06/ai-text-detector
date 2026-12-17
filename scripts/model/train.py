import argparse
import hashlib
import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from detector import paths
from detector.eval.metrics import threshold_at_rate
from detector.model import MODEL_DIR, lm
from detector.model.features import FEATURES, per_token
from detector.model.text import normalise

CACHE = paths.ARTIFACTS / "model_cache"
FPR = 0.02


def cached_stats(text: str) -> np.ndarray:
    norm, _ = normalise(text)
    key = hashlib.sha1(f"{lm.REVISION}\n{norm}".encode()).hexdigest()
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    stats, _ = lm.token_stats(norm)
    np.save(path, stats)
    return stats


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def trees():
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=0
    )


def folds(label, domain, generator, bucket):
    human = label == 0
    domains = sorted(set(domain))
    generators = sorted(set(generator[~human]))
    for d in domains:
        yield "domain", d, domain != d, domain == d
    for i, g in enumerate(generators):
        held = bucket == i % 4
        yield "generator", g, (generator != g) & ~(human & held), (generator == g) | (human & held)
    for d in domains:
        for g in generators:
            train = (domain != d) & (generator != g)
            test = (domain == d) & (human | (generator == g))
            yield "both", f"{d} x {g}", train, test


def measure(model, x, y, train, test) -> dict:
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    seen = cross_val_predict(model, x[train], y[train], cv=cv, method="predict_proba")[:, 1]
    model.fit(x[train], y[train])
    p = model.predict_proba(x[test])[:, 1]
    human, ai = p[y[test] == 0], p[y[test] == 1]
    return {
        "n_human": len(human),
        "n_ai": len(ai),
        "auc": float(roc_auc_score(y[test], p)),
        "ai_caught": float(np.mean(ai >= threshold_at_rate(human.tolist(), FPR))),
        "human_flagged_with_train_threshold": float(
            np.mean(human >= threshold_at_rate(seen[y[train] == 0].tolist(), FPR))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate the detector.")
    parser.add_argument("--data", default=paths.PROCESSED / "train.jsonl")
    args = parser.parse_args()
    with open(args.data, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    CACHE.mkdir(parents=True, exist_ok=True)

    start = time.time()
    rows = []
    for i, record in enumerate(records, 1):
        stats = cached_stats(record["text"])
        rows.append(per_token(stats).mean(0))
        if i % 500 == 0:
            print(f"features {i}/{len(records)} {time.time() - start:.0f}s", flush=True)
    x = np.array(rows)
    basic = x[:, : FEATURES.index("perplexity_ratio")]
    y = np.array([r["label"] == "ai" for r in records], dtype=int)
    domain = np.array([r["domain"] for r in records])
    generator = np.array([r["generator"] or "" for r in records])
    bucket = np.array([int(hashlib.sha1(r["id"].encode()).hexdigest(), 16) % 4 for r in records])
    words = np.array([[r["n_words"]] for r in records], dtype=float)

    candidates = {
        "logistic": (logistic, x),
        "logistic_base_model_only": (logistic, basic),
        "trees": (trees, x),
        "length_only_control": (logistic, words),
    }
    threadpool_limits(1)
    results = {}
    for name, (make, features) in candidates.items():
        results[name] = [
            {"kind": kind, "held_out": held, **measure(make(), features, y, train, test)}
            for kind, held, train, test in folds(y, domain, generator, bucket)
        ]

    keys = ("auc", "ai_caught", "human_flagged_with_train_threshold")
    for name, rows in results.items():
        print(f"\n## {name}")
        for kind in ("domain", "generator", "both"):
            part = [r for r in rows if r["kind"] == kind]
            mean = " ".join(f"{k}={np.mean([r[k] for r in part]):.3f}" for k in keys)
            low = min(part, key=lambda r: r["ai_caught"])
            print(
                f"{kind}: mean {mean}; worst ai_caught={low['ai_caught']:.3f} ({low['held_out']})"
            )
            if kind != "both":
                for r in part:
                    print(f"  {r['held_out']:12s} " + " ".join(f"{k}={r[k]:.3f}" for k in keys))

    final = logistic().fit(x, y)
    scaler, regression = final[0], final[1]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    saved = {
        "lm": [name for name, _ in lm.MODELS],
        "lm_revision": lm.REVISION,
        "features": list(FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": regression.coef_[0].tolist(),
        "intercept": float(regression.intercept_[0]),
        "n_train": len(records),
    }
    (MODEL_DIR / "model.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    (MODEL_DIR / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nsaved {MODEL_DIR} after {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
