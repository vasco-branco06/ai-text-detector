import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from detector.paths import PROCESSED, VAULT

SEED = 20261216
MANIFESTS = PROCESSED / "manifests"
BINS = [(100, 199), (200, 299), (300, 499), (500, None)]
FIELDS = ["id", "text", "label", "source", "domain", "generator", "group", "n_words"]


def text_hash(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def bin_of(n_words):
    for low, high in BINS:
        if n_words >= low and (high is None or n_words <= high):
            return low
    return None


def record(text, label, source, domain, generator, ident=None):
    text = text.strip()
    return {
        "id": ident or f"{source}-{text_hash(text)[:20]}",
        "text": text,
        "label": label,
        "source": source,
        "domain": domain,
        "generator": generator,
        "group": f"{domain}:{generator}" if generator else domain,
        "n_words": len(text.split()),
    }


def validate(rec):
    assert list(rec) == FIELDS, "fields"
    assert rec["label"] in ("human", "ai", None), "label"
    assert rec["text"] and rec["n_words"] == len(rec["text"].split()), "n_words"
    assert (rec["generator"] is None) == (rec["label"] != "ai"), "generator"
    assert rec["group"] and rec["source"] and rec["domain"] and rec["id"], "group"


def used_hashes(exclude=()):
    seen = set()
    for path in MANIFESTS.glob("*.json"):
        if path.stem not in exclude:
            seen.update(json.loads(path.read_text(encoding="utf-8"))["hashes"])
    return seen


def write_split(name, records, extra=None):
    sealed = name.startswith("sealed")
    path = (VAULT if sealed else PROCESSED) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for rec in records:
        validate(rec)
    hashes = [text_hash(r["text"]) for r in records]
    assert len(set(hashes)) == len(hashes), "duplicate inside split"
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    path.write_bytes(data)
    count = lambda key: dict(sorted(Counter(str(key(r)) for r in records).items()))
    manifest = {
        "name": name,
        "n": len(records),
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "labels": count(lambda r: r["label"]),
        "sources": count(lambda r: r["source"]),
        "domains": count(lambda r: r["domain"]),
        "generators": count(lambda r: r["generator"]),
        "groups": count(lambda r: r["group"]),
        "length_bins": count(lambda r: f"{r['label']}:{bin_of(r['n_words'])}"),
        "hashes": sorted(hashes),
        **(extra or {}),
    }
    (MANIFESTS / f"{name}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    shown = {k: v for k, v in manifest.items() if k not in ("hashes", "groups")}
    print(json.dumps(shown, indent=1), flush=True)


def sample_by(records, key, cap, rng):
    buckets = defaultdict(list)
    for rec in records:
        buckets[key(rec)].append(rec)
    out = []
    for name in sorted(buckets, key=str):
        items = buckets[name]
        out += rng.sample(items, min(cap, len(items)))
    return out


def round_robin(records, key, n, rng):
    buckets = defaultdict(list)
    for rec in records:
        buckets[key(rec)].append(rec)
    queues = [rng.sample(buckets[k], len(buckets[k])) for k in sorted(buckets, key=str)]
    out = []
    while len(out) < n and any(queues):
        for queue in queues:
            if queue and len(out) < n:
                out.append(queue.pop())
    return out


def cut_to_words(text, target):
    ends = [m.end() for m in re.finditer(r"[.!?][\"'”’)]*(?=\s|$)", text)]
    best = None
    for end in ends:
        if len(text[:end].split()) > target:
            break
        best = end
    return text[:best].strip() if best else None


def rng_for(name):
    return random.Random(f"{SEED}-{name}")
