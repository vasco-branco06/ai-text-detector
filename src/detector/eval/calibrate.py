import math

from detector.eval.metrics import LENGTH_BINS, Z, threshold_at_rate, wilson

NEVER_AI = 1.01
NEVER_HUMAN = -0.01


def min_human_n(target: float) -> int:
    return math.ceil(Z**2 * (1 - target) / target)


def allowed_rate(n: int, target: float) -> float:
    k = 0
    while wilson(k + 1, n)[1] <= target:
        k += 1
    return k / n


def inside(record: dict, low: int, high: int | None) -> bool:
    return low <= record["n_words"] and (high is None or record["n_words"] <= high)


def calibrate(records: list[dict], target: float = 0.02) -> tuple[list[dict], list[dict]]:
    if not 0 < target < 1:
        raise ValueError("target must be between 0 and 1")
    need = min_human_n(target)

    def scores(label: str, low: int, high: int | None) -> list[float]:
        return [r["p_ai"] for r in records if r["label"] == label and inside(r, low, high)]

    groups = []
    start = None
    for low, high in LENGTH_BINS:
        start = low if start is None else start
        if len(scores("human", start, high)) >= need:
            groups.append((start, high))
            start = None
    if start is not None:
        first = groups.pop()[0] if groups else start
        groups.append((first, None))

    bins, info = [], []
    for low, high in groups:
        human, ai = scores("human", low, high), scores("ai", low, high)
        t_ai = NEVER_AI
        if len(human) >= need:
            t_ai = threshold_at_rate(human, allowed_rate(len(human), target))
        t_human = NEVER_HUMAN
        if len(ai) >= need:
            mirrored = threshold_at_rate([-p for p in ai], target)
            t_human = min(-mirrored, math.nextafter(t_ai, -math.inf))
        bins.append({"min_words": low, "max_words": high, "t_human": t_human, "t_ai": t_ai})
        info.append(
            {
                "min_words": low,
                "max_words": high,
                "n_human": len(human),
                "n_ai": len(ai),
                "min_n_needed": need,
                "can_say_ai": t_ai != NEVER_AI,
                "can_say_human": t_human != NEVER_HUMAN,
            }
        )
    return bins, info
