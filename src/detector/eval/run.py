import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime

from detector import paths
from detector.eval.calibrate import calibrate, min_human_n
from detector.eval.metrics import gallery, slices, summarize

SPLITS = ("train", "calibration", "nonnative")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(paths.REPO), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def with_scores(records: list[dict], score_batch) -> list[dict]:
    scores = score_batch([r["text"] for r in records])
    if len(scores) != len(records):
        raise ValueError(f"model returned {len(scores)} scores for {len(records)} texts")
    if not all(0 <= p <= 1 for p in scores):
        raise ValueError("model returned a score outside [0, 1]")
    return [{**r, "p_ai": float(p)} for r, p in zip(records, scores)]


def write_json(path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def pct(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def row(name: str, m: dict) -> str:
    ci = m["human_flagged_as_ai_ci95"]
    interval = "n/a" if ci is None else f"{pct(ci[0])} to {pct(ci[1])}"
    cells = [
        name,
        str(m["n_human"]),
        str(m["n_ai"]),
        pct(m["human_flagged_as_ai"]),
        interval,
        pct(m["ai_caught"]),
        pct(m["unsure_rate"]),
        pct(m["tpr_at_fpr"]),
    ]
    return "| " + " | ".join(cells) + " |"


def report(split: str, config: dict, metrics: dict) -> str:
    header = [
        "| slice | human | AI | human flagged as AI | 95% interval "
        + "| AI caught | unsure | TPR at fixed FPR |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines = [f"# Evaluation: {split}", "", f"Commit: {config['commit']}"]
    if split in ("train", "calibration"):
        lines.append(f"Warning: {split} was used to build the detector, so this is optimistic.")
    m = metrics["overall"]
    lines += ["", *header, row("overall", m), ""]
    lines.append(
        f"Correct: human {pct(m['human_accuracy'])}, AI {pct(m['ai_accuracy'])}. "
        f"AI called human: {pct(m['ai_called_human'])}. "
        f"Under 100 words (excluded): {m['n_too_short']}."
    )
    for name, group in metrics["slices"].items():
        lines += ["", f"## By {name}", "", *header]
        lines += [row(str(value), s) for value, s in group.items()]
    lines += ["", "## Human text scored most like AI", ""]
    lines += [
        f"- {e['p_ai']:.3f} {e['verdict']} {e['source']} {e['id']}: {e['snippet']}"
        for e in metrics["gallery"]
    ]
    return "\n".join(lines) + "\n"


def run(split: str, score_batch, target: float = 0.02, recalibrate: bool = False):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    split_path = paths.PROCESSED / f"{split}.jsonl"
    thresholds_path = paths.ARTIFACTS / "thresholds.json"
    data_files = [split_path]
    calibration = None
    if recalibrate:
        calibration_path = paths.PROCESSED / "calibration.jsonl"
        data_files.append(calibration_path)
        calibration = with_scores(read_jsonl(calibration_path), score_batch)
        bins, info = calibrate(calibration, target)
        write_json(thresholds_path, {"bins": bins})
    else:
        bins = json.loads(thresholds_path.read_text(encoding="utf-8"))["bins"]
        info = None
    if split == "calibration" and calibration is not None:
        records = calibration
    else:
        records = with_scores(read_jsonl(split_path), score_batch)

    model_dir = paths.ARTIFACTS / "model"
    config = {
        "split": split,
        "target_fpr": target,
        "recalibrated": recalibrate,
        "min_human_n_for_target": min_human_n(target),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "data_sha256": {p.name: sha256(p) for p in data_files},
        "model_sha256": {
            p.relative_to(model_dir).as_posix(): sha256(p)
            for p in sorted(model_dir.rglob("*"))
            if p.is_file()
        },
        "bins": bins,
        "calibration_info": info,
    }
    metrics = {
        "overall": summarize(records, bins, target),
        "slices": slices(records, bins, target),
        "gallery": gallery(records, bins),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = paths.RUNS / f"{stamp}-{split}"
    write_json(out / "config.json", config)
    write_json(out / "metrics.json", metrics)
    (out / "report.md").write_text(report(split, config, metrics), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the detector on a split.")
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--calibrate", action="store_true", help="rewrite thresholds.json first")
    parser.add_argument("--target", type=float, default=0.02, help="max human-flagged-as-AI rate")
    args = parser.parse_args(argv)
    from detector.model import score_batch

    out = run(args.split, score_batch, args.target, args.calibrate)
    print((out / "report.md").read_text(encoding="utf-8").split("\n## ")[0])
    print(f"Saved to {out}")
