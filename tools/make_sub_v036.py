"""Reproducible builder for v036:
  1. Stage-3 multi-paradigm reranker blend: v023 + M4-M9 + 7-model diverse Stage-2 residual deltas
     (SoftLGB + CatBoost QSM + CatBoost Soft + calibrated LambdaRank r=90 + rank_xendcg + Standalone CB + 2-seed Set-Transformer)
  2. 4-Family Mega Counter-Physics v2 (B1_LGB31 + B2_LGB63 + B3_CB6_fast + B4_MLP [const_noobs]),
     weights selected strictly on 4-window CV (122k random feeds)
  3. Tightened forward val->test Empirical Bayes (a=0.15, w=0.30) + prior-split f5 jump (+0.15 * df5_prior)
  4. Fixed same_uid later_feed positive hits (+1e3) + same-user repeat-impression negative certainty (-3.0)
"""

import glob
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
from tools.make_sub3 import zscore
from tools.make_sub_v035 import fixed_hits
from tools.score_global_choices import get_base, paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1")
S2_DIR = Path("runs/stage2-full-v1")
MC_DIR = Path("runs/mega-counter-v2")


def raw_f5(split):
    files = sorted(glob.glob(f"{DATA}/{split}/impressions/part-*.parquet"))
    return np.concatenate([pl.read_parquet(f, columns=["f5"])["f5"].explode().to_numpy() for f in files]).astype(np.float32)


def same_user_repeat_neg_mask(split):
    m = np.load(NN / split / "m.npy")
    uid = np.repeat(np.load(NN / split / "user_id.npy"), m)
    iid = np.load(NN / split / "item_id.npy")
    ts = np.repeat(np.load(NN / split / "timestamp.npy").astype(np.int64), m)
    df = pl.DataFrame({"row": np.arange(len(iid), dtype=np.int32), "u": uid, "i": iid, "ts": ts}).filter(pl.col("u") > 0)
    df = df.sort(["u", "i", "ts"]).with_columns([
        (pl.col("ts").shift(-1).over(["u", "i"]) - pl.col("ts")).alias("dt_next"),
        pl.col("ts").rank().over(["u", "i"]).alias("ord"),
    ])
    mask = np.zeros(len(iid), dtype=bool)
    mask[df.filter(pl.col("dt_next").is_not_null())["row"].to_numpy()] = True
    mask[df.filter(pl.col("ord") > 1)["row"].to_numpy()] = True
    return mask


def stage2_residual_delta(split, m):
    s_L = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy") for i in range(1, 7)], axis=0)
    s_M = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split}_scores.npy") for i in range(4, 10)], axis=0)
    s_Q = np.mean([np.load(f"runs/seq/pod_sync2/{k}/{split}_scores.npy") for k in ("Q1", "Q2", "Q3m", "Q4m")], axis=0)
    s_base = 0.55 * s_L + 0.35 * s_M + 0.10 * s_Q
    sz_base = zscore(s_base, m)

    s1 = zscore(np.load(S2_DIR / f"{split}_S1_res_lgb_soft.npy"), m)
    s2 = zscore(np.load(S2_DIR / f"{split}_S2_res_cb_qsm.npy"), m)
    s3 = zscore(np.load(S2_DIR / f"{split}_S3_res_cb_soft.npy"), m)
    s4 = zscore(s_base + 0.30 * (np.load(S2_DIR / f"{split}_S4_res_lgb_lam90.npy") - s_base), m)
    s5 = zscore(np.load(S2_DIR / f"{split}_S5_res_lgb_xendcg.npy"), m)
    s7 = zscore(np.load(S2_DIR / f"{split}_S7_stand_cb_soft.npy"), m)
    s8 = zscore(np.load(S2_DIR / f"{split}_S8_set_transformer.npy"), m)

    return (
        0.12 * (s1 - sz_base)
        + 0.12 * (s2 - sz_base)
        + 0.18 * (s3 - sz_base)
        + 0.10 * (s4 - sz_base)
        + 0.08 * (s5 - sz_base)
        + 0.25 * (s7 - sz_base)
        + 0.15 * (s8 - sz_base)
    )


def select_counter_weights_4win():
    tr_y = np.load(CACHE / "train_y.npy")
    tr_init = np.load(CACHE / "train_init.npy")
    tr_sizes = np.load(CACHE / "train_sizes.npy")
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])

    o1 = np.load(MC_DIR / "oof_b1.npy")
    o2 = np.load(MC_DIR / "oof_b2.npy")
    o3 = np.load(MC_DIR / "oof_b3.npy")
    o4 = np.load(MC_DIR / "oof_b4.npy")

    def ev(w):
        o = w[0] * o1 + w[1] * o2 + w[2] * o3 + w[3] * o4
        oc = np.where(has_tr, o, o[~has_tr].mean())
        return float(ndcg_by_group(tr_y, tr_init + 0.90 * oc, tr_sizes, (None,))["ndcg"].mean())

    cands = [
        (0.35, 0.35, 0.30, 0.00),
        (0.40, 0.30, 0.30, 0.00),
        (0.30, 0.30, 0.40, 0.00),
        (0.35, 0.25, 0.40, 0.00),
        (0.50, 0.50, 0.00, 0.00),
    ]
    print("=== 4-WINDOW CV COUNTER-PHYSICS WEIGHT SELECTION (122k random feeds) ===")
    for tag, w in [("B1_only", (1, 0, 0, 0)), ("B2_only", (0, 1, 0, 0)), ("B3_CB6", (0, 0, 1, 0)), ("B4_MLP", (0, 0, 0, 1))]:
        print(f"  {tag:12s}: 4win={ev(w):.6f}")
    best_w, best_nd = None, -1.0
    for w in cands:
        nd = ev(w)
        print(f"  w={w}: 4win={nd:.6f}")
        if nd > best_nd:
            best_nd, best_w = nd, w
    print(f"  -> Selected on 4-window CV: w={best_w} (4win={best_nd:.6f})")
    return best_w, best_nd


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (m_v > 150)

    v026_v, hits_v_old = get_base("val")
    v026_nd = ndcg_by_group(y_v, v026_v + 1e3 * hits_v_old, m_v, (None,))["ndcg"]
    v023_zv = np.load(CACHE / "val_z.npy")
    v023_zt = np.load(CACHE / "test_z.npy")

    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])

    d_top_v = stage2_residual_delta("val", m_v)
    d_top_t = stage2_residual_delta("test", m_t)

    base_zv = zscore(v023_zv + 0.075 * (M_zv - L_zv) + 0.20 * d_top_v, m_v)
    base_zt = zscore(v023_zt + 0.075 * (M_zt - L_zt) + 0.20 * d_top_t, m_t)
    tau_v, c_v = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))

    w_b, nd_4win = select_counter_weights_4win()
    b_v = sum(w * np.load(MC_DIR / f"val_b{i}.npy") for w, i in zip(w_b, (1, 2, 3, 4)))
    b_t = sum(w * np.load(MC_DIR / f"test_b{i}.npy") for w, i in zip(w_b, (1, 2, 3, 4)))
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy")[:, 0])
    b_vc = np.where(has_v, b_v, b_v[~has_v].mean())
    b_tc = np.where(has_t, b_t, b_t[~has_t].mean())

    hits_v, _, n_hv = fixed_hits("val")
    hits_t, old_ht, new_ht = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")

    # Also add val->test repeat (uid, item_id) where val y=0!
    val_uid_r = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    val_iid = np.load(NN / "val/item_id.npy")
    test_uid_r = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    test_iid = np.load(NN / "test/item_id.npy")
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t[vt_rep["row"].to_numpy()] = True

    val_score = tau_v * base_zv + 0.92 * b_vc + 1e3 * hits_v - 3.0 * neg_v
    nd = ndcg_by_group(y_v, val_score, m_v, (None,))["ndcg"]
    pa = paired(nd, v026_nd, m_v > 0)
    pf = paired(nd, v026_nd, fit_v)
    pt = paired(nd, v026_nd, tune_v)
    pl_late = paired(nd, v026_nd, late_v)
    pll = paired(nd, v026_nd, late_long)

    # Compare vs v035 local as well
    b1_v = np.load(MC_DIR / "val_b1.npy")
    b1_vc = np.where(has_v, b1_v, b1_v[~has_v].mean())
    v35_base_v = v023_zv + 0.075 * (M_zv - L_zv)
    tau35, _ = fit_init(v35_base_v, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    nd35 = ndcg_by_group(y_v, tau35 * v35_base_v + 0.90 * b1_vc + 1e3 * hits_v, m_v, (None,))["ndcg"]
    p35 = paired(nd, nd35, m_v > 0)
    p35_late = paired(nd, nd35, late_v)

    print(f"\n=== V036 LOCAL VAL AUDIT (BEFORE val->test EB) ===")
    print(f"  all  : {nd.mean():.6f} (vs v026 {pa['delta']:+.6f} CI95 {pa['cluster_ci95']}, vs v035 {p35['delta']:+.6f})")
    print(f"  fit  : {nd[fit_v].mean():.6f} (vs v026 {pf['delta']:+.6f})")
    print(f"  tune : {nd[tune_v].mean():.6f} (vs v026 {pt['delta']:+.6f})")
    print(f"  late : {nd[late_v].mean():.6f} (vs v026 {pl_late['delta']:+.6f}, vs v035 {p35_late['delta']:+.6f})")
    print(f"  llong: {nd[late_long].mean():.6f} (vs v026 {pll['delta']:+.6f})")

    # Fresh val -> test Empirical Bayes (a=0.15, w=0.30) + prior-split f5 jump (+0.15 * df5_prior)
    p_val_prior = expit(tau_v * base_zv - np.log(np.repeat(m_v, m_v)) + c_v)
    f5_v = raw_f5("val")
    f5_t = raw_f5("test")
    ts_v = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior, "f5": f5_v, "ts": ts_v}).sort("ts").group_by("item_id").agg([
        pl.len().alias("cnt"),
        pl.col("y").sum().alias("pos"),
        pl.col("p").sum().alias("exp_pos"),
        pl.col("f5").last().alias("last_f5"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid, "f5": f5_t}).join(agg_val, on="item_id", how="left").sort("row")
    cnt_t = tj["cnt"].fill_null(0).to_numpy().astype(np.float64)
    pos_t = tj["pos"].fill_null(0.0).to_numpy().astype(np.float64)
    exp_t = tj["exp_pos"].fill_null(0.0).to_numpy().astype(np.float64)
    eb_test = np.where(cnt_t > 0, np.log((pos_t + 0.15) / (exp_t + 0.15)), 0.0)
    df5_prior_t = np.where(cnt_t > 0, (f5_t - tj["last_f5"].fill_null(0.0).to_numpy()), 0.0)
    print(f"\n  val->test EB coverage: {(cnt_t>0).sum()} rows ({(cnt_t>0).mean():.4f}), pos>0: {(pos_t>0).sum()}")
    print(f"  test later_feed hits: {old_ht} -> {new_ht} | same-user repeat neg rows: {int(neg_t.sum())}")

    test_raw = tau_v * base_zt + 0.92 * b_tc + 0.30 * eb_test + 0.15 * df5_prior_t + 1e3 * hits_t - 3.0 * neg_t
    out_path = Path("runs/submissions/v036_stage2_mega4_eb15_later.parquet")
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"  VALIDATED: {check}")
    print(f"  WRITTEN: {out_path} | SHA256: {sha}")

    report = {
        "submission": str(out_path),
        "sha256": sha,
        "counter_weights_4win": list(w_b),
        "counter_4win_ndcg": nd_4win,
        "val_all_before_eb": float(nd.mean()),
        "val_vs_v026": pa,
        "val_vs_v035": p35,
        "val_late_vs_v026": pl_late,
        "val_late_vs_v035": p35_late,
        "val_tune_vs_v026": pt,
        "val_llong_vs_v026": pll,
        "test_eb_active_rows": int((cnt_t > 0).sum()),
        "test_eb_pos_rows": int((pos_t > 0).sum()),
        "test_later_feed_hits": int(new_ht),
        "test_same_user_neg_rows": int(neg_t.sum()),
    }
    out_path.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
