"""Future-f5 correction on top of a blend, with exact counter decoding and a same-user watch level.

Same idea as f5_future.py (a later observation of an item that carries an updated f5 is evidence about an earlier
click), but:
  * f5 is decoded exactly: it is a rational (clicks+1)/(impr+62) on the *global* production counters, so two
    observations of the same item reveal the exact integer delta of clicks. The float32 subtraction
    `raw_delta = f5_later - f5_q` loses that (26745 of 150098 val pairs have a decoded click increment while the
    float32 difference is <= 0). Decoded delta click / impression / rate features are added.
  * a second observation set restricted to the same user's later feeds is computed (a view of the item from the
    same person is stronger evidence than one from a random stranger).

usage: f5_future2.py <out.parquet|-> <alpha> <w>:<run dir> ...

NOTE (2026-11-17 review): the "exact decoding" does not hold. Fraction(float32).limit_denominator(2_000_000) returns
fractions with a median denominator of ~1.2M for the continuous f5 values (only 1/62, 61/62 and 0 are exact), i.e. the
dc / di / dr / slept / su_dc features are float32 rounding noise. This tool produced v028 (Public 0.39155, below v026
0.39261 built with f5_future.py); keep f5_future.py as the production correction.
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
LAGS = (0.0, 0.5, 2.0, 6.0)
SOURCES = (("R90", 6), ("R85b", 4))
OBSERVER_SHARE = {"R90": 1.0, "R85b": 0.64}
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.9,
              lambda_l2=20.0, verbose=-1)  # fmt: skip


def raw_column(split, col):
    files = sorted(glob.glob(f"{DATA}/{split}/impressions/part-*.parquet"))
    return np.concatenate([pl.read_parquet(f, columns=[col])[col].explode().to_numpy() for f in files])


def decode_map(values):
    """f5 = (clicks + 1) / (impressions + 62). Map each distinct float32 to its exact (clicks, impressions)."""
    uniq, codes = np.unique(values, return_inverse=True)
    # denominators of continued-fraction convergents of each distinct value
    d, q = np.zeros(len(uniq)), np.zeros(len(uniq))
    from fractions import Fraction
    for k, v in enumerate(uniq):
        fr = Fraction(float(v)).limit_denominator(2_000_000)
        q[k], d[k] = fr.numerator - 1, fr.denominator - 62
    return q[codes].astype(np.float32), d[codes].astype(np.float32)


def future_feats(q, o):
    base = min(int(q["ts"].min()), int(o["ts"].min()))
    grp = lambda d: d["win"].astype(np.int64) * (1 << 31) + d["item"].astype(np.int64)  # noqa: E731
    og, qg = grp(o), grp(q)
    order = np.lexsort((o["ts"], og))
    og, ot, ov = og[order], o["ts"][order].astype(np.int64), o["f5"][order].astype(np.float32)
    okey = (og << TS_BITS) + (ot - base)
    n = len(okey)
    rev = og[::-1]
    off = np.cumsum(np.r_[0, rev[1:] != rev[:-1]]).astype(np.float64) * 4.0
    smax = (np.maximum.accumulate(ov[::-1] + off) - off)[::-1]
    smin = -(np.maximum.accumulate(-ov[::-1] + off) - off)[::-1]
    qt, qv = q["ts"].astype(np.int64), q["f5"].astype(np.float32)
    qkey = (qg << TS_BITS) + (qt - base)
    end = np.searchsorted(okey, (qg + 1) << TS_BITS, side="left")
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
            for tag in ("b", "c"):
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


def user_feats(q, o):
    """First strictly later observation of the same (window, item, user); NaN if none."""
    base = int(min(q["ts"].min(), o["ts"].min()))
    kg = (o["win"].astype(np.int64) << 42) + (o["item"].astype(np.int64) << 12) + o["user"].astype(np.int64)
    kq = (q["win"].astype(np.int64) << 42) + (q["item"].astype(np.int64) << 12) + q["user"].astype(np.int64)
    order = np.lexsort((o["ts"], kg))
    kg, ot, ov = kg[order], o["ts"][order].astype(np.int64), o["f5"][order].astype(np.float32)
    okey = (kg << TS_BITS) + (ot - base)
    qt, qv = q["ts"].astype(np.int64), q["f5"].astype(np.float32)
    qkey = (kq << TS_BITS) + (qt - base)
    n = len(okey)
    nx = np.searchsorted(okey, qkey, side="right")
    end = np.searchsorted(okey, (kq + 1) << TS_BITS, side="left")
    ok = nx < end
    j = np.minimum(nx, n - 1)
    out = dict(
        su_d=np.where(ok, ov[j] - qv, np.nan),
        su_v=np.where(ok, ov[j], np.nan),
        su_dt=np.where(ok, (ot[j] - qt) / 3600.0, np.nan),
    )
    return {k: v.astype(np.float32) for k, v in out.items()}


def matrix(q, o, f4, m_rep, t_end):
    x = future_feats(q, o)
    x.update(user_feats(q, o))
    x["rem_h"] = ((t_end - q["ts"]) / 3600.0).astype(np.float32)
    x.update(f5=q["f5"].astype(np.float32), f4=f4.astype(np.float32), m=m_rep.astype(np.float32))
    qc, qi = decode_map(q["f5"].astype(np.float32))
    av = x["a0_v"].astype(np.float32)
    oc, oi = decode_map(np.where(np.isnan(av), 0, av).astype(np.float32))
    x["dc"] = np.where(np.isnan(av), np.nan, oc - qc)              # exact click increment (observer - query)
    x["di"] = np.where(np.isnan(av), np.nan, oi - qi)              # impression increment
    x["dr"] = x["dc"] / (x["di"] + 62.0)                           # implied click-through of the interval
    x["slept"] = ((x["a0_d"] <= 0) & (x["dc"] > 0)).astype(np.float32)
    x["su_dc"] = np.where(np.isnan(x["su_v"]), np.nan, decode_map(np.where(np.isnan(x["su_v"]), 0, x["su_v"]).astype(np.float32))[0] - qc)
    cols = list(x)
    return np.stack([x[c] for c in cols], 1), cols, ~np.isnan(x["a0_d"])


def fit_init(z, m_rep, y):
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
    user_all = np.asarray(load("user_id"))
    item_all = np.asarray(load("item_id"))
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
        parts.append(dict(item=item_all[rows], ts=np.repeat(ts_all[feeds], m), f5=f5_all[rows], f4=f4_all[rows],
                          user=user_all[feeds].repeat(m), m_rep=m_rep, y=y, init=tau * z - np.log(m_rep) + c,
                          obs=np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m)))  # fmt: skip
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    d["win"] = (d["ts"] - (d["ts"].min() // DAY) * DAY) // (4 * DAY)
    w_end = np.zeros(d["win"].max() + 1, np.int64)
    np.maximum.at(w_end, d["win"], d["ts"])
    d["t_end"] = w_end[d["win"]]
    return d


def split_matrix(split):
    m = np.load(f"{NN}/{split}/m.npy")
    ts = np.repeat(np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64), m)
    q = dict(item=np.load(f"{NN}/{split}/item_id.npy"), ts=ts, f5=raw_column(split, "f5"),
             user=np.repeat(np.load(f"{NN}/{split}/user_id.npy"), m), win=np.zeros(len(ts), np.int64))
    return matrix(q, q, raw_column(split, "f4"), np.repeat(m, m), np.full(len(ts), ts.max()))


def main():
    out, alpha = sys.argv[1], float(sys.argv[2])
    runs = [(float(a.split(":", 1)[0]), a.split(":", 1)[1]) for a in sys.argv[3:]]
    d = train_set()
    q = {k: d[k] for k in ("item", "ts", "f5", "user", "win")}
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
