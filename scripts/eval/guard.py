import hashlib
import json
import sys

import numpy as np

from detector import model, paths
from detector.eval.guard import no_false_accusation
from detector.model import lm

CACHE = paths.ARTIFACTS / "model_cache"


def with_cache(compute):
    def stats(norm):
        path = CACHE / f"{hashlib.sha1(f'{lm.REVISION}\n{norm}'.encode()).hexdigest()}.npy"
        if path.exists():
            stats = np.load(path)
            return stats, np.zeros((len(stats), 2), dtype=np.int64)
        result = compute(norm)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, result[0])
        return result

    return stats


def main() -> int:
    lm.token_stats = with_cache(lm.token_stats)
    path = paths.PROCESSED / "nonnative.jsonl"
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    scores = model.score_batch([r["text"] for r in records])
    scored = [{**r, "p_ai": p} for r, p in zip(records, scores)]
    bins = json.loads(model.thresholds_path().read_text(encoding="utf-8"))["bins"]
    result = no_false_accusation(scored, bins)
    status = "PASS" if result["ok"] else "FAIL"
    print(
        f"{status}: {result['flagged']:.2%} of {result['n_human']} non-native human essays flagged "
        f"as AI, 95% upper bound {result['upper_95']:.2%}, limit {result['limit']:.0%}"
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
