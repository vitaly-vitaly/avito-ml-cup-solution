"""Find randomized-looking training orders with paired, label-free permutation controls."""

import argparse
import ctypes
import json
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

from tools.session_factors import ar
from tools.slate_neighbors import offsets, ptr

OUT = Path("runs/order-fingerprint-v1")


def features():
    src = Path(__file__).with_suffix(".cpp")
    lib = OUT / "fingerprint.so"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared", str(src), "-o", str(lib)], check=True
    )
    fn = ctypes.CDLL(str(lib.resolve())).fingerprint
    m, fid, pos, cat, cl = [ar("train", k) for k in ("m", "feed_id", "pos", "category_id", "cl")]
    co = offsets(m)
    raw = [ar("train", k) for k in ("f1", "f2", "f3", "f4", "f5", "pq_u", "st_ic", "st_ip")]
    arrays = [
        np.lib.format.open_memmap(OUT / f"{k}.npy", mode="w+", dtype=np.float32, shape=(len(m), 59))
        for k in ("observed", "shuffled")
    ]
    for i in range(0, len(m), 12000):
        j = min(i + 12000, len(m))
        s = slice(co[i], co[j])
        x = np.column_stack([r[s] for r in raw]).astype(np.float32)
        x[:, 6:] = np.log1p(np.maximum(0, x[:, 6:]))
        groups = np.column_stack(
            [cat[s], cl[s], cl[s] // 64, raw[1][s].view(np.uint16), raw[2][s].view(np.uint16)]
        ).astype(np.int32)
        fn(
            j - i,
            ptr(offsets(m[i:j])),
            ptr(pos[s]),
            ptr(x),
            ptr(groups),
            ptr(fid[i:j]),
            ptr(arrays[0][i:j]),
            ptr(arrays[1][i:j]),
            10,
        )
        if i % 600000 == 0:
            print("permutation features", i, flush=True)


def fit():
    actual, shuffled = [np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ("observed", "shuffled")]
    m, uid, fid, ts = (ar("train", k) for k in ("m", "user_id", "feed_id", "timestamp"))
    split = np.where(uid > 0, uid, -1 - fid).astype(np.uint64)
    fold = ((split * 2654435761) >> 16) % 10
    rng = np.random.default_rng(369)
    f = np.flatnonzero(fold < 7)
    f = rng.choice(f, 300000, replace=False)
    test = rng.choice(np.flatnonzero(fold >= 7), 90000, replace=False)

    # Use order-dependent characteristics only. Matching each example to its own shuffle
    # removes marginal composition and length differences from the classification task.
    def dataset(indices):
        return (np.vstack([actual[indices], shuffled[indices]]), np.repeat([1, 0], len(indices)))

    x, y = dataset(f)
    model = lgb.train(
        dict(
            objective="binary",
            learning_rate=0.06,
            num_leaves=31,
            min_data_in_leaf=250,
            force_col_wise=True,
            num_threads=8,
            seed=369,
            verbosity=-1,
        ),
        lgb.Dataset(x, label=y),
        260,
    )
    xx, yy = dataset(test)
    hold_scores = model.predict(xx, num_threads=8)
    n = len(test)
    auc = (rankdata(hold_scores)[yy == 1].sum() - n * (n + 1) / 2) / (n * n)
    threshold = float(np.quantile(hold_scores[yy == 0], 0.65))
    prob = np.empty(len(m), np.float32)
    for i in range(0, len(m), 150000):
        j = min(i + 150000, len(m))
        prob[i:j] = model.predict(actual[i:j], num_threads=8)
    model.save_model(str(OUT / "classifier.txt"))
    np.save(OUT / "prob.npy", prob)
    adv = np.load("artifacts/random_feeds/train_adv.npy", mmap_mode="r")
    previous = np.unique(
        np.concatenate([np.load(f"artifacts/random_feeds/nets/feeds_{k}.npy") for k in ("R90", "R85b")])
    )
    prev_mask = np.zeros(len(m), bool)
    prev_mask[previous] = True
    excluded = np.unique(np.concatenate([ar(s, "user_id") for s in ("val", "test")]))
    ok = (uid == 0) | ~np.isin(uid, excluded)
    # A wide composition gate and a conservative display-order gate. Use exact size matching
    # so large, easier-to-classify feeds cannot explain a difference in downstream quality.
    eligible = ok & ~prev_mask & (adv > 0.20)
    groups = [
        np.flatnonzero(eligible & (prob < threshold)),
        np.flatnonzero(prev_mask & ok),
        np.flatnonzero(eligible & (prob >= threshold)),
    ]
    selections = [[] for _ in groups]
    period_size = m * 2 + ((ts - ts.min()) // (7 * 86400)).clip(max=1)
    propensity_bin = np.minimum(19, (20 * adv).astype(np.int8))
    for key in np.unique(period_size):
        left, old, right = [g[period_size[g] == key] for g in groups]
        paired = []
        for bucket in np.unique(propensity_bin[left]):
            a, b = left[propensity_bin[left] == bucket], right[propensity_bin[right] == bucket]
            limit = min(len(a), len(b))
            if limit:
                paired.append(
                    np.column_stack(
                        [rng.choice(a, limit, replace=False), rng.choice(b, limit, replace=False)]
                    )
                )
        if not paired or not len(old):
            continue
        pair = np.vstack(paired)
        n = min(250, len(pair), len(old))
        subset = pair[rng.choice(len(pair), n, replace=False)]
        for out, v in zip(selections, (subset[:, 0], rng.choice(old, n, replace=False), subset[:, 1])):
            out.append(v)
    np.save(OUT / "matched.npy", np.column_stack([np.concatenate(v) for v in selections]))
    diag = {}
    y = ar("train", "target")
    pos = ar("train", "pos")
    co = offsets(m)
    for arm, chunks in zip(("discovered", "existing", "control"), selections):
        feeds = np.sort(np.concatenate(chunks))
        np.save(OUT / f"feeds_{arm}.npy", feeds)
        size = m[feeds]
        rr = np.repeat(co[feeds], size) + np.arange(size.sum()) - np.repeat(offsets(size)[:-1], size)
        p = pos[rr]
        observed_y = y[rr]
        first = p == np.repeat(np.minimum.reduceat(p, offsets(size)[:-1]), size)
        diag[arm] = dict(
            feeds=len(feeds),
            rows=len(rr),
            first_ctr=float(observed_y[first].mean()),
            ctr=float(observed_y.mean()),
            mean_adv=float(adv[feeds].mean()),
            mean_prod=float(prob[feeds].mean()),
        )
    stats = dict(
        auc_actual_vs_shuffled=float(auc),
        threshold=threshold,
        diagnostic_feeds=len(test),
        eligible_beyond_previous=int(len(groups[0])),
        selection=diag,
    )
    (OUT / "fit.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["features", "fit"])
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.stage == "features":
        features()
    else:
        fit()
