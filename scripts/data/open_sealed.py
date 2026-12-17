import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime

from detector.paths import PROCESSED, VAULT

NAMES = ("sealed_human", "sealed_ai")
LOG = VAULT / "openings.log"


def load(who, reason, confirm=False, names=NAMES):
    if not confirm:
        raise PermissionError("refusing to open the sealed sets without confirm=True")
    if not who.strip() or not reason.strip():
        raise ValueError("who and reason are required")
    paths = [VAULT / f"{name}.jsonl" for name in names]
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "who": who,
        "reason": reason,
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    for p in paths:
        expected = json.loads((PROCESSED / "manifests" / f"{p.stem}.json").read_text("utf-8"))
        if entry["files"][p.name] != expected["file_sha256"]:
            raise ValueError(f"{p.name} does not match its manifest")
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    rows = []
    for p in paths:
        with p.open(encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Open the sealed sets. Every opening is logged.")
    parser.add_argument("--who", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if not args.confirm:
        sys.exit("refused: pass --confirm to open the sealed sets (the opening will be logged)")
    for rec in load(args.who, args.reason, confirm=True):
        sys.stdout.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
