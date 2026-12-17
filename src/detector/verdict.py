MIN_WORDS = 100


def verdict(p_ai: float, n_words: int, bins: list[dict]) -> str:
    if n_words < MIN_WORDS:
        return "unsure"
    for b in bins:
        if b["min_words"] <= n_words and (b["max_words"] is None or n_words <= b["max_words"]):
            if p_ai >= b["t_ai"]:
                return "likely_ai"
            if p_ai <= b["t_human"]:
                return "likely_human"
            break
    return "unsure"
