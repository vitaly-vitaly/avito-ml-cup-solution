"""Audit fixed-endpoint history pilots on chronological late val only."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito.metrics import ndcg_by_group  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(candidate, reference):
    delta = candidate - reference
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    return {"candidate_ndcg": float(candidate.mean()), "reference_ndcg": float(reference.mean()),
            "delta": float(delta.mean()), "paired_standard_error": se,
            "approximate_95pct_interval": [float(delta.mean() - 1.96 * se), float(delta.mean() + 1.96 * se)]}


def evaluate(source, output):
    sizes = np.load("artifacts/nn/val/m.npy")
    timestamp = np.load("artifacts/nn/val/timestamp.npy")
    late = timestamp >= np.quantile(timestamp, 0.7)
    rows = np.repeat(late, sizes)
    y = np.load("artifacts/nn/val/target.npy")[rows]
    late_sizes = sizes[late]
    scores, initial, configs, inventory = {}, {}, {}, {}
    common = ("warmup_steps", "adapt_steps", "lr", "batch_size", "context_length", "budget", "max_feeds", "seed")
    for name, mode in {"E0": "none", "E1": "next-event", "E2": "supervised"}.items():
        root = source / name
        report = json.loads((root / "log.json").read_text())
        if report["args"]["mode"] != mode or report["args"]["smoke"] != "False":
            raise ValueError(f"Unexpected pilot mode: {name}")
        configs[name] = {k: report["args"][k] for k in common}
        configs[name].update(init=report["init_sha256"], code=report["source_sha256"])
        if configs[name] != configs["E0"]:
            raise ValueError("Pilots have different initialization, source or common settings")
        for filename, target in (("val_scores.npy", scores), ("initial_late_scores.npy", initial)):
            raw = np.load(root / filename)
            if raw.shape != rows.shape or not np.isfinite(raw).all():
                raise ValueError(f"Incomplete pilot predictions: {name}/{filename}")
            target[name] = ndcg_by_group(y, raw[rows], late_sizes, cutoffs=(None,))["ndcg"]
        if abs(scores[name].mean() - report["final_late_ndcg"]) > 1e-10:
            raise ValueError(f"Copied predictions disagree with training report: {name}")
        if abs(initial[name].mean() - report["initial_late_ndcg"]) > 1e-10:
            raise ValueError(f"Initial predictions disagree with report: {name}")
        inventory[name] = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
                           for p in sorted(root.iterdir()) if p.is_file()}
    comparisons = {name: difference(scores[name], initial[name]) for name in scores}
    vs_control = difference(scores["E1"], scores["E0"])
    vs_supervised = difference(scores["E1"], scores["E2"])
    passed = bool(vs_control["delta"] >= 0.0015 and comparisons["E1"]["delta"] >= 0.0015
                  and vs_control["approximate_95pct_interval"][0] > 0)
    report = {"late_feeds": int(late.sum()), "common_config": configs["E0"],
              "initial_ndcg": {name: float(v.mean()) for name, v in initial.items()},
              "versus_initial": comparisons, "next_event_vs_no_warmup": vs_control,
              "next_event_vs_supervised_warmup": vs_supervised, "gate_passed": passed,
              "decision": "Gate passed; inspect supervised control before any longer run." if passed else
                          "Fixed pilot gate failed; do not launch longer pretraining or test inference.",
              "caveat": "Development late-val estimate; initialization previously selected on all val. Early predictions are in-sample. Public unknown.",
              "long_feeds": {}}
    for threshold in (150, 256):
        mask = late_sizes > threshold
        if mask.sum() >= 2:
            report["long_feeds"][str(threshold)] = {"feeds": int(mask.sum()),
                "next_event_vs_no_warmup": difference(scores["E1"][mask], scores["E0"][mask]),
                "next_event_vs_initial": difference(scores["E1"][mask], initial["E1"][mask])}
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    inventory["val_data"] = {str(p): sha(p) for p in [Path(f"artifacts/nn/val/{n}.npy") for n in ("m", "target", "timestamp")]}
    (output / "artifact_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/next-event/gpu"))
    p.add_argument("--output", type=Path, default=Path("runs/next-event"))
    args = p.parse_args()
    evaluate(args.source, args.output)
