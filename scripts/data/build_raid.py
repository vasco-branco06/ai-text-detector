import csv
import hashlib
import io
import re
from concurrent.futures import ThreadPoolExecutor

import requests
from common import bin_of, record, rng_for, round_robin, text_hash, used_hashes, write_split

REVISION = "865cac74188466cb0c3b7574a10204007b57a459"
URL = f"https://huggingface.co/datasets/liamdugan/raid/resolve/{REVISION}/train.csv"
MB = 1_000_000
BLOCK = MB
TRAIN_DOMAINS = ["abstracts", "poetry", "recipes", "reddit"]
CALIBRATION_DOMAINS = ["news", "reviews"]
CALIBRATION_GENERATORS = ["gpt4", "mistral", "mistral-chat"]
TRAIN_GENERATORS = [
    "chatgpt", "cohere", "cohere-chat", "gpt2", "gpt3", "llama-chat", "mpt", "mpt-chat",
]
REGIONS = {
    "abstracts": [(0, 55), (471, 550)],
    "news": [(3112, 3181), (3622, 3721)],
    "poetry": [(4898, 4958), (5291, 5360)],
    "recipes": [(6164, 6224), (6596, 6685)],
    "reddit": [(7647, 7706), (8069, 8148)],
    "reviews": [(9031, 9071), (9286, 9345)],
}
ROW = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12},", re.MULTILINE)
CAP = {"train": 300, "calibration": 400}
LONG = (400, 499)


def fetch(start):
    headers = {"Range": f"bytes={start}-{start + BLOCK - 1}"}
    for attempt in range(4):
        try:
            reply = requests.get(URL, headers=headers, timeout=120)
            reply.raise_for_status()
            assert reply.status_code == 206
            return reply.content
        except (requests.RequestException, AssertionError):
            if attempt == 3:
                raise


def rows_in(chunk):
    text = chunk.decode("utf-8", "ignore")
    first = ROW.search(text)
    if not first:
        return []
    rows = list(csv.reader(io.StringIO(text[first.start():])))[:-1]
    return [r for r in rows if len(r) == 11]


def is_long(rec, domain):
    return rec["domain"] == domain and LONG[0] <= rec["n_words"] <= LONG[1]


def match_long(records, chosen):
    rng = rng_for("calibration-long")
    taken = {r["id"] for r in chosen}
    added, dropped = [], set()
    for domain in CALIBRATION_DOMAINS:
        missing = sum(1 if r["label"] == "human" else -1 for r in chosen if is_long(r, domain))
        spare = [r for r in records
                 if is_long(r, domain) and r["label"] == "ai" and r["id"] not in taken]
        shorter = [r for r in chosen if r["domain"] == domain and r["label"] == "ai"
                   and bin_of(r["n_words"]) == bin_of(LONG[0]) and r["n_words"] < LONG[0]]
        n = max(0, min(missing, len(spare), len(shorter)))
        added += round_robin(spare, lambda r: r["generator"], n, rng)
        dropped |= {r["id"] for r in rng.sample(shorter, n)}
    return [r for r in chosen if r["id"] not in dropped] + added


def main():
    csv.field_size_limit(10**9)
    offsets = []
    for domain, spans in REGIONS.items():
        step = 1 if domain in CALIBRATION_DOMAINS else 2
        offsets += [mb * MB for low, high in spans for mb in range(low, high, step)]
    with ThreadPoolExecutor(8) as pool:
        chunks = list(pool.map(fetch, offsets))
    digest = hashlib.sha256()
    pools = {"train": [], "calibration": []}
    seen = used_hashes(exclude=("train", "calibration"))
    for chunk in chunks:
        digest.update(chunk)
        for row in rows_in(chunk):
            ident, _, _, model, _, _, attack, domain, _, _, text = row
            if attack != "none":
                continue
            if domain in TRAIN_DOMAINS and model in [*TRAIN_GENERATORS, "human"]:
                split = "train"
            elif domain in CALIBRATION_DOMAINS and model in [*CALIBRATION_GENERATORS, "human"]:
                split = "calibration"
            else:
                continue
            human = model == "human"
            rec = record(text, "human" if human else "ai", "raid", domain,
                         None if human else model, ident=f"raid-{ident}")
            key = text_hash(rec["text"])
            if bin_of(rec["n_words"]) and key not in seen:
                seen.add(key)
                pools[split].append(rec)
    extra = {
        "raid_revision": REVISION,
        "bytes_downloaded": sum(map(len, chunks)),
        "downloaded_sha256": digest.hexdigest(),
    }
    for split, records in pools.items():
        rng = rng_for(split)
        out = []
        for domain in sorted({r["domain"] for r in records}):
            for low in (100, 200, 300, 500):
                cell = [r for r in records if r["domain"] == domain and bin_of(r["n_words"]) == low]
                human = [r for r in cell if r["label"] == "human"]
                ai = [r for r in cell if r["label"] == "ai"]
                n = min(len(human), len(ai), CAP[split])
                out += rng.sample(human, n) + round_robin(ai, lambda r: r["generator"], n, rng)
        if split == "calibration":
            out = match_long(records, out)
        rng.shuffle(out)
        write_split(split, out, extra)


if __name__ == "__main__":
    main()
