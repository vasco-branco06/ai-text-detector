import bz2
import csv
import gzip
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET

import requests
from common import bin_of, cut_to_words, record, rng_for, text_hash, used_hashes, write_split

HF = "https://huggingface.co/datasets"
C4 = f"{HF}/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en"
C4_SEALED = f"{C4}/c4-train.00000-of-01024.json.gz"
C4_WILD = f"{C4}/c4-train.00001-of-01024.json.gz"
GUTENBERG = (
    f"{HF}/common-pile/project_gutenberg/resolve/01dc90a5002f8977c7fb03a372c14bca29c65cf1"
    "/v0/documents/00000_pg.jsonl.gz"
)
CATALOG = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
WIKI = "https://dumps.wikimedia.org/archive/enwiki/20100312/enwiki-20100312-pages-articles.xml.bz2"
AGENT = {"User-Agent": "ai-text-detector-dataset-builder"}
CUTOFF = "2022-01-01"
QUOTA = {100: 334, 200: 333, 300: 333}
WILD_QUOTA = {100: 100, 200: 100, 300: 100}
HIGH = {100: 199, 200: 299, 300: 499}
RAID_SOURCES = re.compile(
    r"wikipedia\.|bbc\.|imdb\.|reddit\.|arxiv\.|allrecipes\.|poemhunter\.|gutenberg\."
)
WIKI_PAGES = 6000
PER_BOOK = 5


class Tap:
    def __init__(self, url):
        reply = requests.get(url, headers=AGENT, stream=True, timeout=120)
        reply.raise_for_status()
        self.raw = reply.raw
        self.raw.decode_content = False
        self.bytes = 0
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        chunk = self.raw.read(size)
        self.bytes += len(chunk)
        self.digest.update(chunk)
        return chunk

    def info(self):
        return {"bytes_downloaded": self.bytes, "downloaded_sha256": self.digest.hexdigest()}


def lines(tap):
    with gzip.GzipFile(fileobj=tap) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8"):
            yield json.loads(line)


class Filler:
    def __init__(self, quota, seen, rng, source, domain, label):
        self.left = dict(quota)
        self.seen, self.rng = seen, rng
        self.source, self.domain, self.label = source, domain, label
        self.records = []

    def offer(self, text):
        words = len(text.split())
        open_bins = [b for b, left in self.left.items() if left and words >= b]
        if not open_bins:
            return False
        low = max(open_bins, key=lambda b: (self.left[b], b))
        passage = cut_to_words(text, self.rng.randint(low, HIGH[low]))
        if not passage or bin_of(len(passage.split())) != low:
            return False
        key = text_hash(passage)
        if key in self.seen:
            return False
        self.seen.add(key)
        self.left[low] -= 1
        self.records.append(record(passage, self.label, self.source, self.domain, None))
        return True

    def done(self):
        return not any(self.left.values())


def c4(url, filler):
    tap = Tap(url)
    for doc in lines(tap):
        if doc["timestamp"] >= CUTOFF or RAID_SOURCES.search(doc["url"]):
            continue
        filler.offer(doc["text"])
        if filler.done():
            break
    return tap.info()


def gutenberg(filler):
    catalog = requests.get(CATALOG, headers=AGENT, timeout=300)
    catalog.raise_for_status()
    rows = csv.DictReader(io.StringIO(catalog.content.decode("utf-8")))
    old = {r["Text#"] for r in rows if r["Issued"] < CUTOFF and r["Language"] == "en"}
    tap = Tap(GUTENBERG)
    books = 0
    for doc in lines(tap):
        number = re.search(r"/ebooks/(\d+)", doc["metadata"]["url"])
        if not number or number[1] not in old:
            continue
        paragraphs = [p for p in re.split(r"\n\s*\n", doc["text"].replace("\r", "")) if p.strip()]
        span = range(len(paragraphs) // 5, len(paragraphs) * 4 // 5)
        if len(span) < 50:
            continue
        books += 1
        taken = 0
        for start in filler.rng.sample(span, len(span)):
            chosen, words = [], 0
            for para in paragraphs[start:]:
                chosen.append(para)
                words += len(para.split())
                if words >= 520:
                    break
            raw_lines = [ln for p in chosen for ln in p.split("\n")]
            text = "\n\n".join(" ".join(p.split()) for p in chosen)
            letters = [c for c in text if c.isalpha()]
            prose = sum(map(len, raw_lines)) / len(raw_lines) >= 50
            shouting = sum(c.isupper() for c in letters) > 0.1 * len(letters)
            digits = sum(c.isdigit() for c in text) > 0.02 * len(text)
            if not prose or shouting or digits or "Gutenberg" in text:
                continue
            taken += filler.offer(text)
            if taken == PER_BOOK or filler.done():
                break
        if filler.done():
            break
    return {**tap.info(), "books": books,
            "catalog_sha256": hashlib.sha256(catalog.content).hexdigest()}


def strip_wiki(markup):
    markup = re.sub(r"<!--.*?-->", "", markup, flags=re.DOTALL)
    markup = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", markup, flags=re.DOTALL)
    for pattern in (r"\{\{[^{}]*\}\}", r"\{\|(?:(?!\{\|).)*?\|\}"):
        count = 1
        while count:
            markup, count = re.subn(pattern, "", markup, flags=re.DOTALL)
    markup = re.sub(r"\[\[(?:File|Image|Category):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]", "", markup)
    markup = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", markup)
    markup = re.sub(r"\[https?://[^\s\]]+ ([^\]]*)\]|\[https?://[^\]]*\]", r"\1", markup)
    markup = re.sub(r"</?[a-zA-Z][^>]*>|'{2,}", "", markup)
    markup = markup.replace("&nbsp;", " ").replace("&ndash;", "–").replace("&mdash;", "—")
    markup = re.sub(r"\(\s*[;,]?\s*\)", "", markup)
    kept = []
    for line in markup.split("\n"):
        line = " ".join(line.split())
        if (len(line.split()) >= 30 and line[0] not in "=*#:;|{!"
                and not re.search(r"[\[\]{}|<>]|&\w+;|==", line)):
            kept.append(line)
    return "\n\n".join(kept)


def wikipedia(filler):
    tap = Tap(WIKI)
    pages = []
    with bz2.BZ2File(tap) as stream:
        for _, node in ET.iterparse(stream):
            if node.tag.rsplit("}", 1)[-1] != "page":
                continue
            fields = {child.tag.rsplit("}", 1)[-1]: child for child in node.iter()}
            title, body = fields["title"].text, fields["text"].text or ""
            stamp = fields["timestamp"].text
            node.clear()
            if ":" in title or body.lstrip().upper().startswith("#REDIRECT") or stamp >= CUTOFF:
                continue
            text = strip_wiki(body)
            if len(text.split()) >= 100:
                pages.append(text)
            if len(pages) == WIKI_PAGES:
                break
    for text in filler.rng.sample(pages, len(pages)):
        filler.offer(text)
        if filler.done():
            break
    return tap.info()


def main():
    seen = used_hashes(exclude=("sealed_human", "wild", "sealed_ai"))
    sealed, info = [], {}
    jobs = [
        ("c4", "web", lambda f: c4(C4_SEALED, f)),
        ("gutenberg", "books", gutenberg),
        ("wikipedia-2010", "encyclopedia", wikipedia),
    ]
    for source, domain, job in jobs:
        filler = Filler(QUOTA, seen, rng_for(source), source, domain, "human")
        info[source] = job(filler)
        sealed += filler.records
        print(source, "unfilled:", filler.left, info[source], flush=True)
    rng_for("sealed_human").shuffle(sealed)
    write_split("sealed_human", sealed, {"inputs": info})
    filler = Filler(WILD_QUOTA, seen, rng_for("wild"), "c4-wild", "web", None)
    wild_info = c4(C4_WILD, filler)
    write_split("wild", filler.records, {"inputs": {"c4-wild": wild_info}})


if __name__ == "__main__":
    main()
