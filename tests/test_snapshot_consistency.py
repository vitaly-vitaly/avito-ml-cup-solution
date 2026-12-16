from types import SimpleNamespace

import numpy as np
import pytest

from avito import runpod_watch as watch


def make_snapshot(tmp_path):
    data, run = tmp_path / "data", tmp_path / "M5"
    data.mkdir()
    run.mkdir()
    np.save(data / "target.npy", [0, 1])
    np.save(data / "m.npy", [2])
    np.save(run / "val_scores.npy", [0.1, 0.9])
    (run / "best.pt").write_bytes(b"new checkpoint")
    evidence = {"M5": {"step": 180000, "ndcg": 1.0, "sha256": {
        n: watch.file_sha256(run / n) for n in ("best.pt", "val_scores.npy")}}}
    return data, run, evidence


def test_snapshot_rejects_the_observed_mixed_checkpoint_race(tmp_path):
    data, run, evidence = make_snapshot(tmp_path)
    watch.validate_snapshot(tmp_path, evidence, data)
    (run / "best.pt").write_bytes(b"old checkpoint")
    with pytest.raises(ValueError, match="Source changed during backup"):
        watch.validate_snapshot(tmp_path, evidence, data)


def test_snapshot_rejects_scores_from_another_checkpoint_even_with_valid_hashes(tmp_path):
    data, _, evidence = make_snapshot(tmp_path)
    evidence["M5"]["ndcg"] = 0.5
    with pytest.raises(ValueError, match="Checkpoint and predictions disagree"):
        watch.validate_snapshot(tmp_path, evidence, data)


def test_snapshot_retries_copy_without_restarting_training(tmp_path, monkeypatch):
    calls = []
    args = SimpleNamespace(runs=["M5"], output=tmp_path, snapshot_dir="remote", host="pod", port=22,
                           ssh_key=tmp_path / "key")
    (tmp_path / "remote").mkdir()
    monkeypatch.setattr(watch.subprocess, "run", lambda *a, **kw: calls.append("copy"))
    monkeypatch.setattr(watch, "checkpoint_evidence", lambda a: {"M5": {"step": 180000}})
    monkeypatch.setattr(watch.time, "sleep", lambda n: None)

    def validate(*args):
        calls.append("verify")
        if calls.count("verify") == 1:
            raise ValueError("Source changed during backup")

    monkeypatch.setattr(watch, "validate_snapshot", validate)
    watch.snapshot(args)
    assert calls == ["copy", "verify", "copy", "verify"]
    assert (tmp_path / "remote" / "snapshot_manifest.json").exists()


def test_budget_stop_can_limit_backup_to_one_attempt(tmp_path, monkeypatch):
    copies = []
    args = SimpleNamespace(runs=["M5"], output=tmp_path, snapshot_dir="remote", host="pod", port=22,
                           ssh_key=tmp_path / "key")
    monkeypatch.setattr(watch.subprocess, "run", lambda *a, **kw: copies.append(1))
    monkeypatch.setattr(watch, "checkpoint_evidence", lambda a: {})

    def invalid(*args):
        raise ValueError("Source changed during backup")

    monkeypatch.setattr(watch, "validate_snapshot", invalid)
    with pytest.raises(ValueError, match="Source changed"):
        watch.snapshot(args, max_attempts=1)
    assert len(copies) == 1


@pytest.mark.parametrize("attempts", [1, 3])
def test_transient_transfer_failure_retries_only_within_attempt_limit(tmp_path, monkeypatch, attempts):
    copies = []
    args = SimpleNamespace(runs=["M5"], output=tmp_path, snapshot_dir="remote", host="pod", port=22,
                           ssh_key=tmp_path / "key")
    (tmp_path / "remote").mkdir()

    def transfer(*a, **kw):
        copies.append(1)
        if len(copies) == 1:
            raise watch.subprocess.CalledProcessError(255, ["rsync"])

    monkeypatch.setattr(watch.subprocess, "run", transfer)
    monkeypatch.setattr(watch, "checkpoint_evidence", lambda a: {})
    monkeypatch.setattr(watch.time, "sleep", lambda n: None)
    if attempts == 1:
        with pytest.raises(watch.subprocess.CalledProcessError):
            watch.snapshot(args, max_attempts=attempts)
        assert len(copies) == 1
    else:
        watch.snapshot(args, max_attempts=attempts)
        assert len(copies) == 2
        assert (tmp_path / "remote" / "snapshot_manifest.json").exists()
