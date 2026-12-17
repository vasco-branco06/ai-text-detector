import pandas as pd
from common import record, text_hash, used_hashes, write_split

from detector.paths import RAW
from detector.verdict import MIN_WORDS


def main():
    essays = pd.read_csv(RAW / "ellipse" / "train.csv")["full_text"].dropna()
    seen = used_hashes(exclude=("nonnative",))
    records = []
    for essay in essays:
        key = text_hash(essay)
        if key in seen or len(essay.split()) < MIN_WORDS:
            continue
        seen.add(key)
        records.append(record(essay, "human", "ellipse", "ell-essay", None))
    write_split("nonnative", records, {"inputs": {"ellipse": {"essays_read": len(essays)}}})


if __name__ == "__main__":
    main()
