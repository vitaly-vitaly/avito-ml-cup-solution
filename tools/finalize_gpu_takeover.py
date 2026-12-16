"""Audit the finished GPU ensemble and finish the gated CPU stack experiment."""

import argparse
import ast
import fcntl
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl

from avito import valstack
from avito.runpod_watch import validate_predictions, validate_snapshot
from avito.submission import validate_submission
from tools import finish_gpu_takeover as primary
from tools.make_sub3 import zscore
from tools.probe_gpu_stack import KEYS, dump, nn_row_mapping, paired, sha

WATCH = Path("runs/takeover/2026-11-17")
MAIN = Path("runs/gpu-M-next")
PROBE = Path("runs/gpu-stack-probe")
REFERENCE = Path("runs/vs-allL-s3-soft")
STACK = Path("runs/vs-allLM-s3-soft")
V026 = Path("runs/submissions/v026_v023_f5future_r85_a075.parquet")
SAMPLE = Path("data/competition/sample_submission.parquet")
DEST = Path("runs/submissions")


def read(path):
    return json.loads(path.read_text())


def verify_hashes(sources):
    for path, digest in sources.items():
        if sha(path) != digest:
            raise ValueError(f"Source checksum mismatch: {path}")


def audit_checkpoints(root, evidence):
    import torch

    from avito.seqrank import SeqRanker

    torch.set_num_threads(2)
    for name, expected in evidence.items():
        checkpoint = torch.load(root / name / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["step"] != expected["step"] or checkpoint["ndcg"] != expected["ndcg"]:
            raise ValueError(f"Checkpoint metadata differs from the Runpod snapshot: {name}")
        SeqRanker(**checkpoint["cfg"]).load_state_dict(checkpoint["state"], strict=True)
        if any(not torch.isfinite(weights).all() for weights in checkpoint["state"].values()):
            raise ValueError(f"Non-finite checkpoint weights: {name}")


def audit_main():
    bundle = read(MAIN / "bundle.json")
    runs = bundle["runs"]
    snapshot = WATCH / "remote4090/snapshot_manifest.json"
    evidence = read(snapshot)["runs"]
    if set(evidence) != set(runs) or any("test_scores.npy" not in v["sha256"] for v in evidence.values()):
        raise ValueError("The final snapshot must cover val and test scores for all six networks")
    validate_snapshot(snapshot.parent, evidence)
    validate_predictions(SimpleNamespace(output=WATCH, snapshot_dir="remote4090", runs=runs))
    audit_checkpoints(snapshot.parent, evidence)
    primary.predict(SimpleNamespace(output=MAIN))
    submission = MAIN / "submission.parquet"
    if not pl.read_parquet(submission).equals(pl.read_parquet(MAIN / "submission-copy.parquet")):
        raise ValueError("The reproduced GPU submission differs from the original")
    args = SimpleNamespace(base=Path(bundle["base"]), watch_dir=WATCH, runs=runs)
    for split in ("val", "test"):
        base, change, _ = primary.components(args, split)
        np.testing.assert_array_equal(np.load(MAIN / f"{split}_scores.npy"), base + bundle["alpha"] * change)
    evidence = {
        "snapshot_sha256": sha(snapshot),
        "bundle_sha256": sha(MAIN / "bundle.json"),
        "submission_sha256": sha(submission),
        "submission_check": validate_submission(submission, SAMPLE),
        "checkpoints_strictly_loaded": runs,
        "exact_replay": True,
    }
    dump(MAIN / "audit.json", evidence)
    return bundle


def flat_stack_scores(split, path, column):
    frame = pl.read_parquet(path, columns=[*KEYS, column])
    nn = Path("artifacts/nn") / split
    sizes = np.load(nn / "m.npy")
    keys = pl.DataFrame({
        "feed_id": np.repeat(np.load(nn / "feed_id.npy"), sizes),
        "item_id": np.load(nn / "item_id.npy"),
    })
    values = frame[column].to_numpy()[nn_row_mapping(keys, frame)]
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite stack predictions: {path}")
    return zscore(values, sizes)


def replay_stack_test():
    cfg = read(STACK / "report.json")["args"]
    aligned, models, predictions, drop = (ast.literal_eval(cfg[k]) for k in ("aligned", "models", "npy", "drop"))
    threads = int(cfg["threads"])
    keys, matrix, names, _, _ = valstack.load("test", cfg["cache"], aligned, models, predictions, threads)
    if drop:
        keep = [i for i, name in enumerate(names) if name not in drop]
        matrix, names = matrix[:, keep], [names[i] for i in keep]
    values, model_paths = [], []
    for seed in range(int(cfg["seeds"])):
        for fold in range(int(cfg["folds"])):
            path = STACK / f"model-{seed}-{fold}.txt"
            model = lgb.Booster(model_file=str(path))
            if model.feature_name() != names:
                raise ValueError(f"Stack features differ from saved model: {path}")
            model_paths.append(path)
            values.append(model.predict(matrix, raw_score=True, num_threads=threads))
    saved = pl.read_parquet(STACK / "test_raw.parquet")
    order = nn_row_mapping(keys, saved)
    np.testing.assert_array_equal(np.mean(values, axis=0), saved["raw"].to_numpy()[order])
    return model_paths


def stack_change(split, tau):
    name, col = ("oof.parquet", "score") if split == "val" else ("test_raw.parquet", "raw")
    return tau * 0.20 * (
        flat_stack_scores(split, STACK / name, col) - flat_stack_scores(split, REFERENCE / name, col)
    )


def add_stack(bundle):
    protocol_path = PROBE / "protocol.json"
    protocol = read(protocol_path)
    config = read(PROBE / "probe_config.json")
    verify_hashes(config["source_sha256"])
    argv = protocol["full_oof_argv_if_gate_passes"]
    if not (STACK / "test_raw.parquet").exists():
        subprocess.run(argv, check=True)
    models = replay_stack_test()
    base = Path(bundle["base"])
    tau = read(base / "bundle.json")["tau"]
    cache = Path(bundle["cache"])
    delta = stack_change("val", tau)
    scores = np.load(MAIN / "val_scores.npy") + delta
    nn = Path("artifacts/nn/val")
    sizes, y, timestamp = (np.load(nn / f"{n}.npy") for n in ("m", "target", "timestamp"))
    late = timestamp >= np.quantile(timestamp, 0.7)
    hits = np.load(cache / "val_hits.npy")
    value = primary.counter.metric(y, scores + 1e6 * hits, sizes)
    main_value = primary.counter.metric(y, np.load(MAIN / "val_scores.npy") + 1e6 * hits, sizes)
    old_value = primary.counter.metric(y, np.load(base / "val_scores.npy") + 1e6 * hits, sizes)
    comparisons = {
        name: {"vs_main": paired(value[mask], main_value[mask]), "vs_v026": paired(value[mask], old_value[mask])}
        for name, mask in {"all": np.ones(len(late), bool), "late30": late, "late_long150": late & (sizes > 150)}.items()
    }
    test = np.load(MAIN / "test_scores.npy") + stack_change("test", tau)
    output = STACK / "combined"
    output.mkdir(exist_ok=True)
    np.save(output / "val_scores.npy", scores)
    np.save(output / "test_scores.npy", test)
    submission = output / "submission.parquet"
    check = primary.counter.submission(SimpleNamespace(cache=cache), test, submission)
    sources = [*models, protocol_path, PROBE / "probe_report.json", PROBE / "probe_config.json",
               MAIN / "bundle.json", MAIN / "audit.json", MAIN / "val_scores.npy", MAIN / "test_scores.npy",
               STACK / "report.json", base / "bundle.json", SAMPLE,
               *(run / p for run in (STACK, REFERENCE) for p in ("oof.parquet", "test_raw.parquet")),
               *(Path(f"artifacts/nn/{split}/{n}.npy") for split in ("val", "test") for n in ("feed_id", "item_id", "m")),
               cache / "val_hits.npy", cache / "test_hits.npy"]
    report = {
        "comparisons": comparisons,
        "recommended_for_public_check": all(comparisons["late30"][key]["delta"] > 0 for key in ("vs_main", "vs_v026"))
        and comparisons["late_long150"]["vs_main"]["delta"] >= 0,
        "submission_check": check,
        "source_sha256": {str(p): sha(p) for p in sources},
        "submission_sha256": sha(submission),
        "stack_test_raw_exact_replay": True,
        "caveat": "Grouped OOF for the new stack. Development validation; upstream checkpoint selection used val.",
    }
    dump(output / "bundle.json", report)
    return submission, report


def publish_local(source, name):
    destination = DEST / name
    with tempfile.TemporaryDirectory(dir=DEST) as temp:
        copy = Path(temp) / name
        copy.write_bytes(source.read_bytes())
        validate_submission(copy, SAMPLE)
        copy.replace(destination)
    return {"path": str(destination), "sha256": sha(destination), "public": "unknown"}


def wait_json(path, pid_file, script, tolerate_partial=False):
    while True:
        try:
            return read(path)
        except FileNotFoundError:
            pass
        except json.JSONDecodeError:
            if not tolerate_partial:
                raise
        pid = int(pid_file.read_text())
        proc = Path("/proc") / str(pid)
        try:
            live = script.encode() in (proc / "cmdline").read_bytes()
        except FileNotFoundError:
            live = False
        if not live:
            if path.exists():
                return read(path)
            raise RuntimeError(f"{script} exited without producing {path}")
        time.sleep(60)


def finish():
    state = wait_json(WATCH / "postprocess_state.json", WATCH / "postprocess.pid",
                      "finish_gpu_takeover.py", tolerate_partial=True)
    if state["status"] != "complete":
        raise ValueError(f"GPU assembly did not complete: {state}")
    bundle = audit_main()
    candidates = {}
    if bundle["alpha"] > 0:
        candidates["main"] = publish_local(MAIN / "submission.parquet", "M4_M9_v026_candidate.parquet")
    recommendation = "main" if bundle["recommended_for_public_check"] else "v026"
    dump(WATCH / "finalization.json", {"status": "waiting_for_stack_probe", "candidates": candidates})
    probe = wait_json(PROBE / "probe_report.json", PROBE / "probe.pid", "probe_gpu_stack.py")
    if probe["gate_passed"]:
        dump(WATCH / "finalization.json", {"status": "fitting_and_auditing_stack", "candidates": candidates})
        path, report = add_stack(bundle)
        candidates["stack"] = publish_local(path, "M4_M9_v026_augmented_stack_candidate.parquet")
        if report["recommended_for_public_check"]:
            recommendation = "stack"
    dump(WATCH / "finalization.json", {
        "status": "complete", "probe_gate_passed": probe["gate_passed"], "candidates": candidates,
        "recommended_for_public_check": recommendation if recommendation != "v026" else None,
        "best_confirmed_public": {"path": str(V026), "score": 0.39261},
        "main_audit": str(MAIN / "audit.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with (WATCH / "finalization.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            dump(WATCH / "finalization.json", {"status": "waiting_for_main_ensemble"})
            finish()
        except Exception as error:
            dump(WATCH / "finalization.json", {"status": "error", "error": str(error)})
            print(f"Finalization failed: {error}", file=sys.stderr, flush=True)
            raise
