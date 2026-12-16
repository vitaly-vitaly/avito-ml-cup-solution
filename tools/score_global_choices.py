"""Fit residuals on early feeds, select on a later tuning block, then report full-list NDCG."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.make_sub3 import zscore
from tools.session_factors import ar

OUT = Path("runs/global-ndcg-v1")
BASE = Path("runs/future-counter-baseline-v026")
CACHE = Path("artifacts/future_counter/v1")
FAMILIES = {
    "latent_f1": "latent-attributes-v1/f1",
    "latent_f2": "latent-attributes-v1/f2",
    "embedding_dynamics": "embedding-dynamics-v1",
    "temporal_slate": "slate-neighbors-v1/neighbors",
    "temporal_pop": "slate-neighbors-v1/pop",
    "history_factors": "session-factors-v1",
    "exposure": "exposure-semantics-v1",
    "item_audience": "item-audience-v1",
}


def raw(split, family, m):
    if family in FAMILIES:
        x = np.load(Path("runs") / FAMILIES[family] / f"{split}_features.npy")
    elif family in ("hard", "uniform", "logq", "no_logq"):
        x = zscore(np.load(f"runs/shortlist-choice-v1/{split}_{family}.npy"), m)[:, None]
    elif family in ("slate_exact", "slate_transfer", "slate_pop"):
        key = "transfer" if family == "slate_transfer" else "exact"
        x = np.load(f"runs/slate-neighbors-v1/{split}_{key}.npy", mmap_mode="r")
        if family == "slate_pop":
            x = x[:, :3]
    elif family.startswith("policy-"):
        arm = family.split("-", 1)[1]
        s = np.load(f"runs/order-fingerprint-v1/{arm}/{split}_full_list.npy")
        x = zscore(s, m)[:, None]
    elif family.startswith("order-"):
        scores = np.load(f"runs/order-fingerprint-v1/{split}_corrections.npy", mmap_mode="r")
        arm = family.split("-", 1)[1]
        if arm == "contrast":
            x = (scores[:, 0] - scores[:, 2])[:, None]
        else:
            index = ("discovered", "existing", "control").index(arm)
            x = scores[:, index : index + 1]
    elif family.startswith("aligned-"):
        arm = family.split("-", 1)[1]
        x = zscore(np.load(f"runs/aligned-actions-v1/{split}_{arm}.npy"), m)[:, None]
    elif family == "counterfactual":
        x = np.load(f"runs/semantic-sequence-v1/{split}_counterfactual.npy")
    elif family == "sequence_ensemble":
        # Give the position-sampled and uniform-sampled training branches equal total weight.
        # The uniform branch has three related checkpoints, including its full-slate refinements.
        weights = {"position": 0.5, "uniform": 1 / 6, "full_list": 1 / 6, "smooth_ndcg": 1 / 6}
        x = sum(
            w * zscore(np.load(f"runs/semantic-sequence-v1/{split}_{name}.npy"), m)
            for name, w in weights.items()
        )[:, None]
    elif family.startswith("sequence"):
        model = family.split("-", 1)[1]
        x = zscore(np.load(f"runs/semantic-sequence-v1/{split}_{model}.npy"), m)[:, None]
    else:
        raise ValueError(family)
    if not np.isfinite(x).all() or x.shape[0] != m.sum():
        raise ValueError(f"Invalid {family} features")
    return np.asarray(x, dtype=np.float32)


def splits():
    ts, u = ar("val", "timestamp"), ar("val", "user_id")
    first, second = np.quantile(ts, [0.45, 0.70])
    tune = (ts >= first) & (ts < second)
    late = ts >= second
    tune &= ~np.isin(u, np.unique(u[late & (u > 0)]))
    fit = (ts < first) & ~np.isin(u, np.unique(u[(tune | late) & (u > 0)]))
    return fit, tune, late


def fit_residual(x, base, y, m, sel, mode):
    mask = np.repeat(sel, m)
    xf = x[mask].astype(np.float64)
    b, yy, mm = base[mask], y[mask], m[sel]
    mean = xf.mean(0)
    scale = np.maximum(0.03, xf.std(0))
    xf = (xf - mean) / scale
    xf = np.column_stack([b, xf])
    start = np.r_[0, mm.cumsum()[:-1]]
    dc = 1 / np.log2(2 + np.arange(mm.max()))
    k = np.add.reduceat(yy, start)
    idcg = np.r_[0, dc.cumsum()][k]
    if mode == "list":
        t = yy / np.repeat(idcg, mm)
        mass = k / idcg
        den = mass.sum()

        def loss(w):
            s = xf @ w
            mx = np.maximum.reduceat(s, start)
            es = np.exp(s - np.repeat(mx, mm))
            z = np.add.reduceat(es, start)
            return (mass @ (np.log(z) + mx) - t @ s) / den, xf.T @ (es * np.repeat(mass / z, mm) - t) / den
    else:
        pos, neg, pw = [], [], []
        for a, n, ideal in zip(start, mm, idcg):
            sl = slice(a, a + n)
            p = np.flatnonzero(yy[sl])
            q = np.flatnonzero(yy[sl] == 0)
            if not len(p) or not len(q):
                continue
            rank = np.argsort(np.argsort(-b[sl], kind="stable"), kind="stable")
            weights = np.abs(dc[rank[p, None]] - dc[rank[q]]) / ideal
            # Ordinary queries carry comparable total mass across candidate counts.
            weights /= max(1, len(q))
            pos.append(a + np.repeat(p, len(q)))
            neg.append(a + np.tile(q, len(p)))
            pw.append(weights.ravel())
        pair = xf[np.concatenate(pos)] - xf[np.concatenate(neg)]
        weights = np.concatenate(pw)
        weights /= weights.sum()

        def loss(w):
            margin = pair @ w
            return weights @ np.logaddexp(0, -margin), -pair.T @ (weights * expit(-margin))

    reg = 0.015

    def obj(w):
        v, g = loss(w)
        return v + 0.5 * reg * w[1:] @ w[1:], g + reg * np.r_[0.0, w[1:]]

    w0 = np.r_[1.0, np.zeros(x.shape[1])]
    opt = minimize(
        obj,
        w0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.2, 4.0)] + [(None, None)] * x.shape[1],
        options={"maxiter": 180, "ftol": 1e-10},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return mean, scale, opt.x[1:] / opt.x[0]


def get_base(split):
    return np.load(BASE / f"{split}_scores.npy"), np.load(CACHE / f"{split}_hits.npy")


def metric(y, s, m):
    return ndcg_by_group(y, s, m, (None,))["ndcg"]


def paired(score, base, mask):
    u = ar("val", "user_id")[mask].astype(np.int64)
    ids = ar("val", "feed_id")[mask].astype(np.int64)
    group = np.where(u > 0, u, -1 - ids)
    _, inverse = np.unique(group, return_inverse=True)
    d = score[mask] - base[mask]
    g = int(inverse.max()) + 1
    se = np.sqrt((np.bincount(inverse, weights=d - d.mean()) ** 2).sum() * g / (g - 1)) / len(d)
    return dict(
        feeds=int(mask.sum()),
        reference=float(base[mask].mean()),
        ndcg=float(score[mask].mean()),
        delta=float(d.mean()),
        cluster_ci95=[float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
    )


def eval_run(families, dest):
    dest.mkdir(parents=True, exist_ok=True)
    m, y = ar("val", "m"), ar("val", "target")
    base, hits = get_base("val")
    train, tune, late = splits()
    train = train & ~np.logical_or.reduceat(hits, np.r_[0, m.cumsum()[:-1]])
    x = np.column_stack([raw("val", f, m) for f in families])
    reference = metric(y, base + 1e3 * hits, m)
    if abs(reference.mean() - 0.3991320216669737) > 1e-10:
        raise ValueError("v026 mismatch")
    best = (float(reference[tune].mean()), 0, "none", None)
    tuning = {}
    hold = np.repeat(tune, m)
    yb = y[hold]
    mb = m[tune]
    bb = (base + 1e3 * hits)[hold]
    for mode in ("list", "lambda"):
        mu, sd, weight = fit_residual(x, base, y, m, train, mode)
        coef = weight / sd
        corr = x[hold] @ coef
        for alpha in (0.25, 0.5, 1.0):
            value = metric(yb, bb + alpha * corr, mb).mean()
            tuning[f"{mode}-{alpha}"] = float(value)
            if value > best[0]:
                best = (float(value), alpha, mode, coef)
    _, alpha, mode, coef = best
    fixed = base + (0 if coef is None else x @ (alpha * coef))
    val = metric(y, fixed + 1e3 * hits, m)
    report = {
        "families": families,
        "objective": mode,
        "alpha": alpha,
        "tuning_scores": tuning,
        "tune_reference": float(reference[tune].mean()),
        "fit_feeds": int(train.sum()),
        "gain_target": 0.02,
        "scores": {
            n: paired(val, reference, idx)
            for n, idx in [("all", m > 0), ("tune", tune), ("late", late), ("late_long", late & (m > 150))]
        },
        "coefficients": None if coef is None else (alpha * coef).tolist(),
    }
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    np.save(dest / "val_scores.npy", fixed)
    print(dest.name, mode, alpha, report["scores"]["late"], flush=True)
    return report


def tree_inputs(split, families):
    m = ar(split, "m")
    base, _ = get_base(split)
    columns = [base.astype(np.float32), np.repeat(np.log1p(m), m), np.repeat(np.log1p(ar(split, "h")), m)]
    columns.extend(ar(split, c) for c in ("category_id", "f1", "f2", "f3", "f4", "f5"))
    columns.extend(raw(split, f, m) for f in families)
    return np.column_stack(columns).astype(np.float32)


def eval_tree(families, dest):
    import lightgbm as lgb

    dest.mkdir(parents=True, exist_ok=True)
    m, y = ar("val", "m"), ar("val", "target")
    base, hits = get_base("val")
    fit, tune, late = splits()
    fit &= ~np.logical_or.reduceat(hits, np.r_[0, m.cumsum()[:-1]])
    rfit, rtune = np.repeat(fit, m), np.repeat(tune, m)
    x = tree_inputs("val", families)
    reference = metric(y, base + 1e3 * hits, m)
    if abs(reference.mean() - 0.3991320216669737) > 1e-10:
        raise ValueError("Incorrect incumbent")
    params = dict(
        objective="lambdarank",
        lambdarank_truncation_level=int(m.max()) + 1,
        label_gain=[0, 1],
        num_leaves=15,
        min_data_in_leaf=400,
        learning_rate=0.025,
        feature_fraction=0.7,
        lambda_l2=25,
        num_threads=6,
        seed=2307,
        verbosity=-1,
    )
    dataset = lgb.Dataset(
        x[rfit], label=y[rfit], group=m[fit], init_score=base[rfit], categorical_feature=[3]
    )
    mdl = lgb.train(params, dataset, 240)
    mdl.save_model(str(dest / "residual.txt"))
    ref = float(reference[tune].mean())
    best, alpha, rounds = ref, 0.0, 0
    tuning = {}
    for n in (40, 120, 240):
        corr = mdl.predict(x[rtune], num_iteration=n, raw_score=True, num_threads=6)
        for scale in (0.25, 0.5, 1.0):
            s = (base + 1e3 * hits)[rtune] + scale * corr
            value = float(metric(y[rtune], s, m[tune]).mean())
            tuning[f"{n}-{scale}"] = value
            if value > best:
                best, alpha, rounds = value, scale, n
    score = base.copy()
    if rounds:
        score += alpha * mdl.predict(x, num_iteration=rounds, raw_score=True, num_threads=6)
    values = metric(y, score + 1e3 * hits, m)
    report = dict(
        families=families,
        objective="LambdaMART",
        alpha=alpha,
        rounds=rounds,
        params=params,
        tuning_scores=tuning,
        tune_reference=ref,
        fit_feeds=int(fit.sum()),
        gain_target=0.02,
        scores={
            k: paired(values, reference, ix)
            for k, ix in [("all", m > 0), ("tune", tune), ("late", late), ("late_long", late & (m > 150))]
        },
    )
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    np.save(dest / "val_scores.npy", score)
    print(dest.name, alpha, rounds, report["scores"]["late"], flush=True)


def infer(dest, output, backbone):
    from types import SimpleNamespace

    from tools.future_counter_experiment import submission

    report = json.loads((dest / "report.json").read_text())
    m = ar("test", "m")
    base, _ = get_base("test")
    pred = base.copy() if backbone == "v026" else np.load("runs/gpu-M-next/test_scores.npy")
    if report["objective"] == "LambdaMART" and report["rounds"]:
        import lightgbm as lgb

        mdl = lgb.Booster(model_file=str(dest / "residual.txt"))
        x = tree_inputs("test", report["families"])
        pred += report["alpha"] * mdl.predict(
            x, num_iteration=report["rounds"], raw_score=True, num_threads=6
        )
    elif report.get("coefficients") is not None:
        x = np.column_stack([raw("test", f, m) for f in report["families"]])
        pred += x @ np.array(report["coefficients"])
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite test score")
    check = submission(SimpleNamespace(cache=CACHE), pred, output)
    print(check, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["eval", "tree", "predict"])
    p.add_argument("--families", nargs="*", default=["history_factors", "hard", "uniform", "exposure"])
    p.add_argument("--name", default="combined")
    p.add_argument("--output", type=Path)
    p.add_argument("--backbone", choices=["v026", "M4_M9"], default="v026")
    args = p.parse_args()
    dest = OUT / args.name
    if args.mode == "eval":
        eval_run(args.families, dest)
    elif args.mode == "tree":
        eval_tree(args.families, dest)
    else:
        if args.output is None:
            p.error("predict requires --output")
        infer(dest, args.output, args.backbone)
