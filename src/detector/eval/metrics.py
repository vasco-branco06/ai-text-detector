import math

from detector.verdict import MIN_WORDS, verdict

Z = 1.96
LENGTH_BINS = [(100, 199), (200, 399), (400, None)]


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + Z**2 / n
    mid = (p + Z**2 / (2 * n)) / d
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / d
    return [max(0.0, mid - half), min(1.0, mid + half)]


def threshold_at_rate(scores: list[float], rate: float) -> float:
    ordered = sorted(scores, reverse=True)
    allowed = int(rate * len(ordered) + 1e-9)
    return math.nextafter(ordered[allowed], math.inf)


def tpr_at_fpr(records: list[dict], fpr: float) -> float | None:
    human = [r["p_ai"] for r in records if r["label"] == "human"]
    ai = [r["p_ai"] for r in records if r["label"] == "ai"]
    if not human or not ai:
        return None
    t = threshold_at_rate(human, fpr)
    return sum(p >= t for p in ai) / len(ai)


def rate(k: int, n: int) -> float | None:
    return k / n if n else None


def summarize(records: list[dict], bins: list[dict], fpr: float) -> dict:
    scored = [r for r in records if r["n_words"] >= MIN_WORDS]
    calls = [(r["label"], verdict(r["p_ai"], r["n_words"], bins)) for r in scored]
    n_human = sum(label == "human" for label, _ in calls)
    n_ai = sum(label == "ai" for label, _ in calls)
    flagged = calls.count(("human", "likely_ai"))
    caught = calls.count(("ai", "likely_ai"))
    return {
        "n_human": n_human,
        "n_ai": n_ai,
        "n_too_short": len(records) - len(scored),
        "human_flagged_as_ai": rate(flagged, n_human),
        "human_flagged_as_ai_ci95": wilson(flagged, n_human),
        "ai_caught": rate(caught, n_ai),
        "human_accuracy": rate(calls.count(("human", "likely_human")), n_human),
        "ai_accuracy": rate(caught, n_ai),
        "ai_called_human": rate(calls.count(("ai", "likely_human")), n_ai),
        "unsure_rate": rate(sum(v == "unsure" for _, v in calls), len(calls)),
        "tpr_at_fpr": tpr_at_fpr(scored, fpr),
    }


def length_bin(n_words: int) -> str:
    for low, high in LENGTH_BINS:
        if high is None and n_words >= low:
            return f"{low}+"
        if high is not None and low <= n_words <= high:
            return f"{low}-{high}"
    return f"<{MIN_WORDS}"


def slices(records: list[dict], bins: list[dict], fpr: float) -> dict:
    keys = {
        "length": lambda r: length_bin(r["n_words"]),
        "domain": lambda r: r.get("domain"),
        "generator": lambda r: r.get("generator"),
        "source": lambda r: r.get("source"),
    }
    result = {}
    for name, key in keys.items():
        groups = {}
        for r in records:
            if key(r) is not None:
                groups.setdefault(key(r), []).append(r)
        result[name] = {
            value: summarize(group, bins, fpr) for value, group in sorted(groups.items())
        }
    return result


def gallery(records: list[dict], bins: list[dict], limit: int = 10) -> list[dict]:
    human = [r for r in records if r["label"] == "human" and r["n_words"] >= MIN_WORDS]
    worst = sorted(human, key=lambda r: r["p_ai"], reverse=True)[:limit]
    return [
        {
            "id": r["id"],
            "source": r.get("source"),
            "domain": r.get("domain"),
            "n_words": r["n_words"],
            "p_ai": r["p_ai"],
            "verdict": verdict(r["p_ai"], r["n_words"], bins),
            "snippet": " ".join(r.get("text", "").split())[:200],
        }
        for r in worst
    ]
