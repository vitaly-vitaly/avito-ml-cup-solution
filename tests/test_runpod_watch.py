from avito.runpod_watch import stop_reason


def test_completed_training_stops_only_after_all_runs_exit():
    progress = {"M4": {"active": False, "test_exists": True}, "M5": {"active": True, "test_exists": True}}
    assert stop_reason(progress, 2, 0.34, 9, 15) is None
    progress["M5"]["active"] = False
    assert stop_reason(progress, 2, 0.34, 9, 15) == "completed"


def test_dead_training_is_stopped_even_without_test_artifacts():
    assert stop_reason({"M4": {"active": False, "test_exists": False}}, 2, 0.34, 9, 15) == "training_exited"


def test_cost_guard_does_not_depend_on_ssh_progress():
    assert stop_reason({}, 30, 0.34, 9, 15) == "gpu_cost_limit"
    assert stop_reason({}, 1, 0.34, 9, 2.99) == "balance_reserve"
    assert stop_reason({}, 1, 0.34, 9, 15) is None


def test_startup_grace_cannot_mask_budget_or_balance_limits():
    progress = {"D0": {"active": False, "test_exists": False}}
    assert stop_reason(progress, 0.01, 0.22, 0.5, 15, 600) is None
    assert stop_reason(progress, 0.2, 0.22, 0.5, 15, 600) == "training_exited"
    assert stop_reason(progress, 3, 0.22, 0.5, 15, 600) == "gpu_cost_limit"
    assert stop_reason(progress, 0.01, 0.22, 0.5, 2.99, 600) == "balance_reserve"


def test_successful_poll_clears_stale_ssh_error_without_resetting_budget(tmp_path, monkeypatch):
    import json
    import time

    from avito import runpod_watch as watch

    started_at = time.time() - 3600
    state = {"pod_id": "testpod", "started_at": started_at, "last_sync": time.time(),
             "max_gpu_dollars": 9.0, "max_rate": 0.34, "status": "watching", "error": "Old SSH error"}
    (tmp_path / "watch_state.json").write_text(json.dumps(state))
    monkeypatch.setattr("sys.argv", ["watch", "--pod-id", "testpod", "--host", "127.0.0.1", "--port", "22",
                                     "--runs", "M4", "--output", str(tmp_path), "--once"])
    monkeypatch.setattr(watch, "api", lambda *a: {"myself": {"clientBalance": 15.0, "pods": [
        {"id": "testpod", "name": "seq-train", "desiredStatus": "RUNNING", "costPerHr": 0.34}]}})
    monkeypatch.setattr(watch, "inspect_remote", lambda a: {"M4": {"active": True, "test_exists": False}})
    monkeypatch.setattr(watch, "snapshot", lambda *a, **kw: None)
    watch.main()
    result = json.loads((tmp_path / "watch_state.json").read_text())
    assert "error" not in result
    assert result["last_success_at"] >= started_at + 3600
    assert result["started_at"] == started_at
    assert result["max_gpu_dollars"] == 9.0
