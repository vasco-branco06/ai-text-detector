from detector.verdict import verdict

BINS = [{"min_words": 100, "max_words": None, "t_human": 0.2, "t_ai": 0.9}]


def test_short_text_is_unsure():
    assert verdict(0.99, 99, BINS) == "unsure"


def test_band():
    assert verdict(0.95, 200, BINS) == "likely_ai"
    assert verdict(0.5, 200, BINS) == "unsure"
    assert verdict(0.1, 200, BINS) == "likely_human"


def test_no_matching_bin_is_unsure():
    assert verdict(0.99, 200, []) == "unsure"
