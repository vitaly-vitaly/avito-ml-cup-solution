"""Future-f5 correction on top of a blend.

f5 is an item-level click-rate counter that production updates within about an hour of a click (f4 is the item's age).
A candidate that shows up again in a later feed of the same split carries its updated f5, which is evidence about
whether it was clicked earlier. A LightGBM residual over the calibrated blend logit learns that evidence on the
random-display train feeds (they have labels, net scores and the same feed density per day as test) and is added
to the blend of val / test. Only unlabelled features of the scored split are used.

usage: f5_future.py <out.parquet|-> <alpha> <w>:<run dir> ...   (run dirs as in make_sub3.py)
"""
import glob
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_sub3 as MS  # noqa: E402

from avito.metrics import ndcg_by_group  # noqa: E402
from avito.submission import validate_submission  # noqa: E402

NN, DATA, NETS = "artifacts/nn", "data/competition", "artifacts/random_feeds/nets"
DAY, TS_BITS = 86400, 22
LAGS = (0.0, 0.5, 2.0, 6.0)  # hours: first later observation at least this far ahead (the counter lags a click by ~1h)
SOURCES = (("R90", 6), ("R85b", 4))  # random-display train feeds with saved scores of that many L nets
OBSERVER_SHARE = {"R90": 1.0, "R85b": 0.64}  # thins the train observers to the test density (~7.2k feeds per day)
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.9,
              lambda_l2=20.0, verbose=-1)  # fmt: skip


def raw_column(split, col):
    """Exact float32 values in the flat candidate order of artifacts/nn (the cache there is float16)."""
    for d in ("f32", "/workspace/avito/f32", "/data/avito_v042/f32"):
        p = Path(d) / f"{split}_{col}.npy"
        if p.exists():
            return np.load(p).astype(np.float32, copy=False)
    files = sorted(glob.glob(f"{DATA}/{split}/impressions/part-*.parquet"))
    return np.concatenate([pl.read_parquet(f, columns=[col])[col].explode().to_numpy() for f in files])


def future_feats(q, o):
    """q, o: dicts of item, ts (seconds), f5, win. For every query row, the observer rows of the same item and window
    at a strictly later time. NaN = no such observation."""
    base = min(int(q["ts"].min()), int(o["ts"].min()))
    grp = lambda d: d["win"].astype(np.int64) * (1 << 31) + d["item"].astype(np.int64)  # noqa: E731
    og, qg = grp(o), grp(q)
    order = np.lexsort((o["ts"], og))
    og, ot, ov = og[order], o["ts"][order].astype(np.int64), o["f5"][order].astype(np.float32)
    okey = (og << TS_BITS) + (ot - base)
    n = len(okey)
    # suffix max / min of the counter inside each (window, item) group
    rev = og[::-1]
    off = np.cumsum(np.r_[0, rev[1:] != rev[:-1]]).astype(np.float64) * 4.0
    smax = (np.maximum.accumulate(ov[::-1] + off) - off)[::-1]
    smin = -(np.maximum.accumulate(-ov[::-1] + off) - off)[::-1]
    qt, qv = q["ts"].astype(np.int64), q["f5"].astype(np.float32)
    qkey = (qg << TS_BITS) + (qt - base)
    end = np.searchsorted(okey, (qg + 1) << TS_BITS, side="left")  # first observer row past the query's group
    out = {}

    def take(nx, tag, with_value):
        ok = nx < end
        j = np.minimum(nx, n - 1)
        out[tag + "_d"] = np.where(ok, ov[j] - qv, np.nan)
        if with_value:
            out[tag + "_v"] = np.where(ok, ov[j], np.nan)
        out[tag + "_dt"] = np.where(ok, (ot[j] - qt) / 3600.0, np.nan)
        return ok, j

    for lag in LAGS:
        nx = np.searchsorted(okey, qkey + int(lag * 3600), side="right")
        ok, j = take(nx, f"a{lag:g}", True)
        if lag == 0.0:
            first = nx
            for tag in ("b", "c"):  # second and third later observation times
                nx = np.where(ok, np.searchsorted(okey, okey[j], side="right"), n)
                ok, j = take(nx, tag, False)
    has = first < end
    last = np.clip(end - 1, 0, n - 1)
    f = np.minimum(first, n - 1)
    out["last_d"] = np.where(has, ov[last] - qv, np.nan)
    out["last_dt"] = np.where(has, (ot[last] - qt) / 3600.0, np.nan)
    out["n_later"] = (end - first).astype(np.float32)
    out["max_d"] = np.where(has, smax[f] - qv, np.nan)
    out["min_d"] = np.where(has, smin[f] - qv, np.nan)
    return {k: v.astype(np.float32) for k, v in out.items()}


def matrix(q, o, f4, m_rep, t_end):
    x = future_feats(q, o)
    x["rem_h"] = ((t_end - q["ts"]) / 3600.0).astype(np.float32)  # time left in the window: how much could have been observed
    x.update(f5=q["f5"].astype(np.float32), f4=f4.astype(np.float32), m=m_rep.astype(np.float32))
    return np.stack(list(x.values()), 1), list(x), ~np.isnan(x["a0_d"])


def fit_init(z, m_rep, y):
    """Blend z-score -> logit: tau * z - log(m) + c (logistic regression, Newton)."""
    tau, c = 1.0, 0.0
    for _ in range(30):
        p = 1 / (1 + np.exp(-(tau * z - np.log(m_rep) + c)))
        w = p * (1 - p)
        g = np.array([((p - y) * z).sum(), (p - y).sum()])
        h = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]])
        tau, c = np.array([tau, c]) - np.linalg.solve(h, g)
    return tau, c


def train_set(seed=0):
    load = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")  # noqa: E731
    m_all, ts_all = np.asarray(load("m")), np.asarray(load("timestamp")).astype(np.int64)
    co = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    f4_all, f5_all = raw_column("train", "f4"), raw_column("train", "f5")
    rng = np.random.default_rng(seed)
    parts = []
    for name, nets in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows = np.concatenate([np.arange(co[f], co[f + 1]) for f in feeds])
        m = m_all[feeds]
        z = sum(MS.zscore(np.load(f"{NETS}/L{i}_{name}.npy"), m) for i in range(1, nets + 1)) / nets
        y = np.asarray(load("target"))[rows].astype(np.float64)
        m_rep = np.repeat(m, m).astype(np.float64)
        tau, c = fit_init(z, m_rep, y)
        parts.append(dict(item=np.asarray(load("item_id"))[rows], ts=np.repeat(ts_all[feeds], m), f5=f5_all[rows], f4=f4_all[rows],
                          m_rep=m_rep, y=y, init=tau * z - np.log(m_rep) + c,
                          obs=np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m)))  # fmt: skip
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d["win"] = (d["ts"] - (d["ts"].min() // DAY) * DAY) // (4 * DAY)  # 4-day windows: the length of the test period
    w_end = np.zeros(d["win"].max() + 1, np.int64)
    np.maximum.at(w_end, d["win"], d["ts"])
    d["t_end"] = w_end[d["win"]]
    return d


def split_matrix(split):
    m = np.load(f"{NN}/{split}/m.npy")
    ts = np.repeat(np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64), m)
    q = dict(item=np.load(f"{NN}/{split}/item_id.npy"), ts=ts, f5=raw_column(split, "f5"), win=np.zeros(len(ts), np.int64))
    return matrix(q, q, raw_column(split, "f4"), np.repeat(m, m), np.full(len(ts), ts.max()))


def main():
    out, alpha = sys.argv[1], float(sys.argv[2])
    runs = [(float(a.split(":", 1)[0]), a.split(":", 1)[1]) for a in sys.argv[3:]]
    d = train_set()
    q = {k: d[k] for k in ("item", "ts", "f5", "win")}
    x, cols, cov = matrix(q, {k: v[d["obs"]] for k, v in q.items()}, d["f4"], d["m_rep"], d["t_end"])
    print(f"train rows {len(x)}, with a later observation {cov.mean():.4f}", flush=True)
    models = [lgb.train({**PARAMS, "seed": s}, lgb.Dataset(x, d["y"], init_score=d["init"]), 300) for s in (1, 2, 3)]
    resid = lambda a: np.mean([mdl.predict(a, raw_score=True) for mdl in models], 0)  # noqa: E731

    zv, mv = MS.blend("val", runs)
    y = np.load(f"{NN}/val/target.npy")
    nd = lambda s: ndcg_by_group(y, s, mv, cutoffs=(None,))["ndcg"]  # noqa: E731
    xv, cols_v, cov_v = split_matrix("val")
    assert cols_v == cols
    tau, _ = fit_init(zv, np.repeat(mv, mv).astype(np.float64), y.astype(np.float64))
    hv = 1e6 * MS.hits("val")[0]
    rv, base = resid(xv), nd(zv + hv)
    print(f"val: blend + later-feed {base.mean():.5f}; later observation for {cov_v.mean():.4f} of candidates; tau {tau:.3f}")
    for a in sorted({0.5, 0.75, 1.0, alpha}):
        g = nd(tau * zv + a * rv + hv) - base
        print(f"   alpha {a}: {base.mean() + g.mean():.5f}  ({g.mean():+.5f} ± {g.std() / np.sqrt(len(g)):.5f})", flush=True)
    if out == "-":
        return
    zt, mt = MS.blend("test", runs)
    xt, _, cov_t = split_matrix("test")
    ht = MS.hits("test")[0]
    print(f"test: later observation for {cov_t.mean():.4f} of candidates, later-feed hits {int(ht.sum())}")
    fr = pl.DataFrame({"feed_id": np.repeat(np.load(f"{NN}/test/feed_id.npy"), mt), "item_id": np.load(f"{NN}/test/item_id.npy"),
                       "s": tau * zt + alpha * resid(xt) + 1e3 * ht})  # fmt: skip
    fr = fr.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("s").max())
    sub = fr.with_columns(score=(pl.col("s").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    print(validate_submission(sub, Path(f"{DATA}/sample_submission.parquet")), flush=True)
    sub.write_parquet(out, compression="zstd")
    print("written", out)


if __name__ == "__main__":
    main()
