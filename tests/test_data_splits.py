import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))

import common

from detector.paths import PROCESSED

SPLITS = ["train", "calibration", "wild", "sealed_human", "sealed_ai"]
SEALED = ["sealed_human", "sealed_ai"]
RAID_BLOCKED_DOMAINS = {"wiki", "books"}


def manifest(name):
    path = common.MANIFESTS / f"{name}.json"
    if not path.exists():
        pytest.fail(f"missing manifest {path}: run the build scripts")
    return json.loads(path.read_text(encoding="utf-8"))


def records(name):
    with (PROCESSED / f"{name}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_no_document_in_two_splits():
    seen = {}
    for name in SPLITS:
        for digest in manifest(name)["hashes"]:
            assert digest not in seen, f"{name} shares a document with {seen[digest]}"
            seen[digest] = name


def test_no_source_in_train_and_sealed():
    train = set(manifest("train")["sources"])
    for name in SEALED:
        assert not train & set(manifest(name)["sources"])
    calibration = set(manifest("calibration")["sources"])
    for name in SEALED:
        assert not calibration & set(manifest(name)["sources"])


def test_calibration_shares_no_domain_or_generator_with_train():
    train, calibration = manifest("train"), manifest("calibration")
    assert not set(train["domains"]) & set(calibration["domains"])
    train_gens = set(train["generators"]) - {"None"}
    calibration_gens = set(calibration["generators"]) - {"None"}
    assert not train_gens & calibration_gens


def test_sealed_ai_generator_is_not_in_training_or_calibration():
    sealed = set(manifest("sealed_ai")["generators"])
    others = set(manifest("train")["generators"]) | set(manifest("calibration")["generators"])
    assert not sealed & others


def test_wikipedia_derived_raid_domains_are_excluded():
    for name in ("train", "calibration"):
        assert not RAID_BLOCKED_DOMAINS & set(manifest(name)["domains"])


def test_processed_files_follow_the_schema():
    for name in ("train", "calibration", "wild"):
        rows = records(name)
        assert len(rows) == manifest(name)["n"]
        for row in rows:
            common.validate(row)
            assert row["n_words"] >= 100
        ids = [row["id"] for row in rows]
        assert len(set(ids)) == len(ids)


def test_manifest_hashes_match_processed_files():
    for name in ("train", "calibration", "wild"):
        hashes = sorted(common.text_hash(row["text"]) for row in records(name))
        assert hashes == manifest(name)["hashes"]


def test_human_and_ai_lengths_are_matched():
    for name in ("train", "calibration", "sealed_human", "sealed_ai"):
        bins = manifest(name)["length_bins"]
        assert all(not key.endswith(":None") for key in bins)
    for name in ("train", "calibration"):
        bins = manifest(name)["length_bins"]
        for key, count in bins.items():
            assert bins[key.replace("human", "ai") if "human" in key else key.replace("ai", "human")] == count


def test_sealed_manifests_have_counts_only_and_labels():
    assert set(manifest("sealed_human")["labels"]) == {"human"}
    assert set(manifest("sealed_ai")["labels"]) == {"ai"}


def test_validate_rejects_bad_records():
    good = common.record("word " * 120, "ai", "s", "d", "g")
    common.validate(good)
    for change in ({"label": "robot"}, {"n_words": 5}, {"generator": None}):
        with pytest.raises(AssertionError):
            common.validate({**good, **change})
