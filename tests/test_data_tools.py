import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))

import build_human
import common
import open_sealed


def test_open_sealed_refuses_without_confirm(tmp_path, monkeypatch):
    monkeypatch.setattr(open_sealed, "LOG", tmp_path / "openings.log")
    with pytest.raises(PermissionError):
        open_sealed.load("tester", "reason", confirm=False)
    assert not (tmp_path / "openings.log").exists()


def test_open_sealed_logs_and_returns(tmp_path, monkeypatch):
    rec = common.record("word " * 120, "human", "s", "d", None)
    for name in open_sealed.NAMES:
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        manifests = tmp_path / "manifests"
        manifests.mkdir(exist_ok=True)
        digest = open_sealed.hashlib.sha256((tmp_path / f"{name}.jsonl").read_bytes()).hexdigest()
        (manifests / f"{name}.json").write_text(json.dumps({"file_sha256": digest}))
    monkeypatch.setattr(open_sealed, "VAULT", tmp_path)
    monkeypatch.setattr(open_sealed, "PROCESSED", tmp_path)
    monkeypatch.setattr(open_sealed, "LOG", tmp_path / "openings.log")
    rows = open_sealed.load("tester", "unit test", confirm=True)
    assert len(rows) == 2
    entry = json.loads((tmp_path / "openings.log").read_text().splitlines()[0])
    assert entry["who"] == "tester" and entry["reason"] == "unit test" and entry["time"]


def test_cut_to_words_ends_on_a_sentence():
    text = "One two three. Four five six seven. Eight nine."
    assert common.cut_to_words(text, 8) == "One two three. Four five six seven."
    assert common.cut_to_words("no ending here at all", 3) is None


def test_bins_start_at_100_words():
    assert common.bin_of(99) is None
    assert common.bin_of(100) == 100
    assert common.bin_of(250) == 200
    assert common.bin_of(900) == 500


def test_strip_wiki_removes_markup():
    para = "The [[River Thames|Thames]] is a river that flows through southern England. " * 3
    text = "{{Infobox river|name=Thames}}\n" + para + "<ref>cite</ref> '''bold''' end of paragraph.\n* list item\n"
    out = build_human.strip_wiki(text)
    assert "[[" not in out and "{{" not in out and "<ref" not in out and "'''" not in out
    assert "Thames" in out and "list item" not in out
