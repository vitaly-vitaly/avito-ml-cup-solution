"""Four-window comparison of NDCG-aware counter training against fixed v031."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import future_counter_experiment as counter  # noqa: E402


def run(args):
    meta, load = counter.arrays(args)
    x, y, init = load("train_x"), load("train_y"), load("train_init")
    window, feed_window, sizes = load("train_window"), load("train_feed_window"), load("train_sizes")
    config = json.loads((args.reference / "cv_config.json").read_text())
    if (Path(config["cache"]).resolve() != args.cache.resolve() or config["rounds"] != args.rounds
            or config["feature_sha256"] != meta["feature_sha256"] or config["params"] != counter.old.PARAMS):
        raise ValueError("Reference models have different data or training settings")
    reference_path = args.reference / "trajectory_oof_residual.npy"
    args.output.mkdir(parents=True, exist_ok=True)
    counter.bind_config(args, meta, "cv")
    binding = {"reference_residual_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
               "reference_config_sha256": hashlib.sha256((args.reference / "cv_config.json").read_bytes()).hexdigest(),
               "alpha": args.alpha}
    path = args.output / "reference.json"
    if path.exists() and json.loads(path.read_text()) != binding:
        raise ValueError("Reference changed since this run started")
    counter.dump(path, binding)
    reference = np.load(reference_path, mmap_mode="r")
    if reference.shape != y.shape:
        raise ValueError("Reference row order/length changed")
    reference_values = counter.metric(y, init + args.alpha * reference, sizes)
    prediction = np.empty(len(y), np.float32)
    report = {"loss": args.loss, "reference": str(args.reference), "features": len(meta["columns"]),
              "alpha": args.alpha, "rounds": args.rounds, "folds": {},
              "caveat": "Development CV; base neural priors are in-sample. No official val or test labels used for model selection."}
    for fold in np.unique(feed_window):
        tr, te = window != fold, window == fold
        path = args.output / f"ndcg-window-{fold}.txt"
        model = lgb.Booster(model_file=str(path)) if path.exists() else counter.train(
            args, x[tr], y[tr], init[tr], 1, sizes[feed_window != fold])
        model.save_model(str(path))
        prediction[te] = model.predict(x[te], raw_score=True, num_threads=args.threads)
        values = counter.metric(y[te], init[te] + args.alpha * prediction[te], sizes[feed_window == fold])
        report["folds"][str(fold)] = {"candidate": float(values.mean()),
                                        "reference": float(reference_values[feed_window == fold].mean()),
                                        "delta": float((values - reference_values[feed_window == fold]).mean())}
        counter.dump(args.output / "cv_report.json", report)
        print("window", int(fold), report["folds"][str(fold)], flush=True)
    values = counter.metric(y, init + args.alpha * prediction, sizes)
    delta = values - reference_values
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    report.update(candidate=float(values.mean()), reference_ndcg=float(reference_values.mean()),
                  delta=float(delta.mean()), paired_standard_error=se,
                  approximate_95pct_interval=[float(delta.mean() - 1.96 * se), float(delta.mean() + 1.96 * se)],
                  positive_windows=sum(f["delta"] > 0 for f in report["folds"].values()))
    report["gate_passed"] = bool(report["approximate_95pct_interval"][0] > 0 and report["positive_windows"] >= 3)
    np.save(args.output / "ndcg_oof_residual.npy", prediction)
    counter.dump(args.output / "cv_report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("artifacts/future_counter/v1"))
    p.add_argument("--reference", type=Path, default=Path("runs/future-counter-v031"))
    p.add_argument("--output", type=Path, default=Path("runs/future-counter-ndcg-v034"))
    p.add_argument("--loss", choices=["ndcg-feed"], default="ndcg-feed")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--alpha", type=float, default=0.75)
    run(p.parse_args())
