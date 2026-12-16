"""Collect M4-M9 after the bounded GPU job and build a candidate over v026.

The mixing coefficient is selected on the early 70% of val. The late 30% is
reported separately; neither number is an independent test of the old models.
"""

import argparse
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import future_counter_experiment as counter  # noqa: E402
import make_sub3 as blend  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def components(args, split):
    base = np.load(args.base / f"{split}_scores.npy")
    sizes = np.load(f"artifacts/nn/{split}/m.npy")
    old, _ = blend.blend(split, [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    new, _ = blend.blend(split, [(1.0, str(args.watch_dir / "remote4090" / name)) for name in args.runs])
    if base.shape != new.shape or not np.isfinite(new).all():
        raise ValueError("Missing, misaligned or non-finite GPU predictions")
    tau = json.loads((args.base / "bundle.json").read_text())["tau"]
    # Original v023/v026 has 30% L nets, 30% fine-tuned L nets, 40% stacks.
    return base, tau * 0.30 * (new - old), sizes


def verify_data(args):
    evidence = json.loads((args.watch_dir / "data_fingerprints.json").read_text())
    for path, expected in evidence.items():
        if sha(path) != expected:
            raise ValueError(f"Local dataset no longer matches the GPU dataset: {path}")


def evaluate(args):
    verify_data(args)
    args.output.mkdir(parents=True, exist_ok=True)
    base, change, sizes = components(args, "val")
    y = np.load("artifacts/nn/val/target.npy")
    ts = np.load("artifacts/nn/val/timestamp.npy")
    late = ts >= np.quantile(ts, 0.7)
    hits = np.load(args.cache / "val_hits.npy")
    base_metric = counter.metric(y, base + 1e6 * hits, sizes)
    trials = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        values = counter.metric(y, base + alpha * change + 1e6 * hits, sizes)
        trials.append((alpha, values))
    alpha, values = max(trials, key=lambda a: (a[1][~late].mean(), -a[0]))
    report = {"alpha": alpha, "selection": "early70_val_only", "trial_early_ndcg": {
        str(a): float(v[~late].mean()) for a, v in trials}, "comparisons": {}}
    for name, mask in {"all": np.ones(len(sizes), bool), "early70": ~late, "late30": late}.items():
        delta = values[mask] - base_metric[mask]
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        report["comparisons"][name] = {"feeds": len(delta), "baseline_ndcg": float(base_metric[mask].mean()),
                                         "candidate_ndcg": float(values[mask].mean()), "delta": float(delta.mean()),
                                         "paired_standard_error": se}
    report["recommended_for_public_check"] = bool(alpha > 0 and report["comparisons"]["late30"]["delta"] > 0)
    report["caveat"] = "Development validation; old networks/stacks/checkpoint selection previously used these labels. Public unknown."
    np.save(args.output / "val_scores.npy", base + alpha * change)
    base_test, change_test, _ = components(args, "test")
    prediction = base_test + alpha * change_test
    np.save(args.output / "test_scores.npy", prediction)
    destination = args.output / "submission.parquet"
    report["submission_check"] = counter.submission(args, prediction, destination)
    sources = []
    for split in ("val", "test"):
        sources += [args.base / f"{split}_scores.npy"]
        sources += [Path(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy") for i in range(1, 7)]
        sources += [args.watch_dir / "remote4090" / name / f"{split}_scores.npy" for name in args.runs]
        sources += [Path(f"artifacts/nn/{split}/{name}.npy") for name in ("feed_id", "item_id", "m")]
        sources += [args.cache / f"{split}_hits.npy"]
    sources += [args.base / "bundle.json", args.watch_dir / "data_fingerprints.json"]
    counter.dump(args.output / "report.json", report)
    counter.dump(args.output / "bundle.json", {**report, "base": str(args.base), "watch_dir": str(args.watch_dir),
                                               "cache": str(args.cache), "runs": args.runs,
                                               "source_sha256": {str(p): sha(p) for p in sources}})
    print(json.dumps(report), flush=True)


def predict(args):
    bundle = json.loads((args.output / "bundle.json").read_text())
    args.base, args.watch_dir, args.cache = (Path(bundle[n]) for n in ("base", "watch_dir", "cache"))
    args.runs = bundle["runs"]
    for name, digest in bundle["source_sha256"].items():
        if sha(name) != digest:
            raise ValueError(f"Source checksum mismatch: {name}")
    verify_data(args)
    base, change, _ = components(args, "test")
    prediction = base + bundle["alpha"] * change
    print(json.dumps(counter.submission(args, prediction, args.output / "submission-copy.parquet")), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["evaluate", "predict", "wait"])
    p.add_argument("--watch-dir", type=Path, default=Path("runs/takeover/2026-11-17"))
    p.add_argument("--base", type=Path, default=Path("runs/future-counter-baseline-v026"))
    p.add_argument("--cache", type=Path, default=Path("artifacts/future_counter/v1"))
    p.add_argument("--output", type=Path, default=Path("runs/gpu-M-next"))
    p.add_argument("--runs", nargs="+", default=[f"M{i}" for i in range(4, 10)])
    args = p.parse_args()
    if args.mode == "predict":
        predict(args)
    elif args.mode == "evaluate":
        evaluate(args)
    else:
        lock = (args.watch_dir / "postprocess.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = json.loads((args.watch_dir / "watch_state.json").read_text())
            if state["status"] in ("stopped", "already_stopped"):
                missing = [r for r in args.runs if not (args.watch_dir / "remote4090" / r / "test_scores.npy").exists()]
                if missing:
                    counter.dump(args.watch_dir / "postprocess_state.json", {"status": "incomplete", "missing_test_scores": missing,
                                                                            "watch_stop_reason": state.get("stop_reason")})
                    raise SystemExit("Training stopped before all test scores were collected; checkpoints retained")
                evaluate(args)
                counter.dump(args.watch_dir / "postprocess_state.json", {"status": "complete", "report": str(args.output / "report.json")})
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
