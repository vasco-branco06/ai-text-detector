import json

import pytest

from detector import paths
from detector.eval.run import main, run


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def fake_records():
    records = []
    for label in ("human", "ai"):
        for i in range(200):
            score = i / 400 + (0.5 if label == "ai" else 0.0)
            records.append(
                {
                    "id": f"{label}-{i}",
                    "text": str(score),
                    "label": label,
                    "source": "fake",
                    "domain": "d",
                    "generator": "g" if label == "ai" else None,
                    "group": "d",
                    "n_words": 150,
                }
            )
    return records


def fake_score(texts):
    return [float(t) for t in texts]


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    for name in ("PROCESSED", "ARTIFACTS", "RUNS", "VAULT"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower())
    write(paths.PROCESSED / "calibration.jsonl", fake_records())
    write(paths.PROCESSED / "nonnative.jsonl", fake_records()[:200])


def test_run_writes_log_and_thresholds(dirs):
    out = run("calibration", fake_score, recalibrate=True)
    config = json.loads((out / "config.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    assert len(config["data_sha256"]["calibration.jsonl"]) == 64
    assert config["commit"]
    assert metrics["overall"]["human_flagged_as_ai"] == 0.0
    assert "optimistic" in (out / "report.md").read_text()
    bins = json.loads((paths.ARTIFACTS / "thresholds.json").read_text())["bins"]
    assert set(bins[0]) == {"min_words", "max_words", "t_human", "t_ai"}

    other = run("nonnative", fake_score)
    assert other != out


def test_sealed_split_is_refused(dirs):
    with pytest.raises(ValueError):
        run("../../vault/sealed_human", fake_score)
    with pytest.raises(SystemExit):
        main(["sealed_human"])


def test_bad_model_output_is_refused(dirs):
    with pytest.raises(ValueError):
        run("calibration", lambda texts: [float("nan")] * len(texts), recalibrate=True)
    assert not (paths.ARTIFACTS / "thresholds.json").exists()


def test_command_uses_the_model(dirs, monkeypatch, capsys):
    monkeypatch.setattr("detector.model.score_batch", fake_score, raising=False)
    main(["nonnative", "--calibrate"])
    assert "Saved to" in capsys.readouterr().out
