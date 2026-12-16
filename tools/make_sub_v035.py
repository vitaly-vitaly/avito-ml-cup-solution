"""Reproducible builder for v035 (Public 0.39353400, +0.000920 vs v026):
v023 + M4-M9 (25% L replacement) + Mega Counter-Physics v2 B1_LGB31 [const_noobs]
+ Fresh val->test Empirical Bayes item click residual + fixed same_uid later_feed hits.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend
from tools.make_sub3 import hits as ms_hits
from tools.score_global_choices import get_base, paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1")


def fixed_hits(split):
    ex, _, _ = ms_hits(split)
    m = np.load(NN / split / "m.npy")
    h = np.load(NN / split / "h.npy")
    ts = np.load(NN / split / "timestamp.npy").astype(np.int64)
    uid = np.load(NN / split / "user_id.npy")
    iid = np.load(NN / split / "item_id.npy")
    hiid = np.load(NN / split / "history__item_id.npy")
    c_feed = np.repeat(np.arange(len(m), dtype=np.int32), m)
    h_feed = np.repeat(np.arange(len(h), dtype=np.int32), h)
    df_c = pl.DataFrame({
        "row": np.arange(len(iid), dtype=np.int32), "item_id": iid,
        "c_feed": c_feed, "c_ts": ts[c_feed], "uid": uid[c_feed],
    }).filter(pl.col("uid") > 0)
    df_h = pl.DataFrame({
        "item_id": hiid, "h_feed": h_feed, "h_ts": ts[h_feed], "uid": uid[h_feed],
    }).filter((pl.col("uid") > 0) & (pl.col("item_id") > 0))
    j = df_c.join(df_h, on=["uid", "item_id"], how="inner").filter(
        (pl.col("h_ts") > pl.col("c_ts")) & (pl.col("h_feed") != pl.col("c_feed"))
    )
    out = ex.copy()
    out[j["row"].unique().to_numpy()] = True
    return out, int(ex.sum()), int(out.sum())


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    _, tune_v, late_v = splits()

    v026_v, hits_v_old = get_base("val")
    v026_nd = ndcg_by_group(y_v, v026_v + 1e3 * hits_v_old, m_v, (None,))["ndcg"]
    v023_zv = np.load(CACHE / "val_z.npy")
    v023_zt = np.load(CACHE / "test_z.npy")

    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])

    base_zv = v023_zv + 0.25 * 0.30 * (M_zv - L_zv)
    base_zt = v023_zt + 0.25 * 0.30 * (M_zt - L_zt)

    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_t = np.load("runs/mega-counter-v2/test_b1.npy")
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy")[:, 0])
    b1_vc = np.where(has_v, b1_v, b1_v[~has_v].mean())
    b1_tc = np.where(has_t, b1_t, b1_t[~has_t].mean())

    tau_v, c_v = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    hits_v, _, _ = fixed_hits("val")
    hits_t, old_ht, new_ht = fixed_hits("test")

    val_score = tau_v * base_zv + 0.90 * b1_vc + 1e3 * hits_v
    nd = ndcg_by_group(y_v, val_score, m_v, (None,))["ndcg"]
    pa = paired(nd, v026_nd, m_v > 0)
    pt = paired(nd, v026_nd, tune_v)
    print(f"VAL: all={nd.mean():.6f} (vs v026 {pa['delta']:+.6f}) tune={pt['delta']:+.6f}")

    p_val_prior = expit(tau_v * base_zv - np.log(np.repeat(m_v, m_v)) + c_v)
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid)), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.25) / (tj["exp_pos"].to_numpy() + 0.25)), 0.0)

    test_raw = tau_v * base_zt + 0.90 * b1_tc + 0.30 * eb_test + 1e3 * hits_t
    out_path = Path("runs/submissions/v035_counter_v2_M_eb_later.parquet")
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    print(check, "SHA256:", hashlib.sha256(out_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
