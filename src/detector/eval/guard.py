from detector.eval.metrics import summarize

LIMIT = 0.02


def no_false_accusation(records: list[dict], bins: list[dict], limit: float = LIMIT) -> dict:
    humans = [r for r in records if r["label"] == "human"]
    result = summarize(humans, bins, limit)
    interval = result["human_flagged_as_ai_ci95"]
    if interval is None:
        raise ValueError("no human texts of 100 words or more to check")
    return {
        "ok": interval[1] <= limit,
        "n_human": result["n_human"],
        "flagged": result["human_flagged_as_ai"],
        "upper_95": interval[1],
        "limit": limit,
    }
