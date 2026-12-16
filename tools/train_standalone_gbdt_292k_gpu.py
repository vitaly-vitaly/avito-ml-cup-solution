"""100% Independent Non-Neural Stage-1 GBDT Ranker Family on 292k Randomized Feeds (< 18 GB Peak RAM!).

ZERO MuonTabR score input — pure non-neural cross-paradigm Stage-1 diversity (CatBoost QuerySoftMax d7 +
XGBoost rank:ndcg / binary d7 & lg63) trained directly on the EXACT same hivaze + f32 + pre2 + gk26 + g16
feature universe:
  - Exact f32 f1..f5 + phi5 + f5 discontinuities + within-feed z-scores & ranks
  - Full hivaze leak-free feature pack: ctx21 (21) + luo5 (5) + covis3 (3) + xp_imp_c50 (1)
  - Optional Gen-3 rolling causal TrajectoryEncoder pre2_6 (6) (auto-included if train_pre2_6.npy exists!)
  - Causal Graph-KNN + ev10 + Semantic-Twin (gk26) + within-feed z-scores
  - Optional causal global16 (g16) + within-category competition + anonymous user_id==0 interactions!
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.f5_future import raw_column
from tools.train_292k_rankers_v2_gpu import feed_z, within_cat_stats

NN = Path("artifacts/nn")


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(x.astype(np.float64), st) / m, m)
    return (x.astype(np.float64) - mu).astype(np.float32)


def build_pure_gbdt_features(
    split: str,
    rows: np.ndarray | None,
    m: np.ndarray,
    h: np.ndarray,
    uid: np.ndarray,
    gk_ev: np.ndarray,
    hfeat_dir: Path,
    g16_dir: Path | None,
    phi_knots: np.ndarray,
    use_pre2: bool = False,
) -> np.ndarray:
    sd = NN / split
    hf = hfeat_dir / split

    def load_col(path: Path) -> np.ndarray:
        arr = np.load(path, mmap_mode="r")
        return np.asarray(arr[rows] if rows is not None else arr)

    cat = load_col(sd / "category_id.npy")
    st_ic = load_col(sd / "st_ic.npy")
    f1, f2, f3, f4, f5 = [
        (raw_column(split, f"f{k}")[rows] if rows is not None else raw_column(split, f"f{k}")).astype(np.float32)
        for k in range(1, 6)
    ]
    ctx21 = np.clip(np.nan_to_num(load_col(hf / "ctx21.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    luo5 = np.nan_to_num(load_col(hf / "luo5.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cov3 = np.nan_to_num(load_col(hf / "covis3.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xp50 = np.nan_to_num(load_col(hf / "xp_imp_c50.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    gk = np.nan_to_num(gk_ev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    top_gk = [0, 1, 2, 3, 4, 7, 9, 11, 13, 15, 16, 17, 19, 22, 24, 25]
    gk_z = np.column_stack([feed_z(gk[:, j], m) for j in top_gk])

    xf = np.clip(f5 * 62.0, 0.0, 61.999)
    k5 = xf.astype(np.int32)
    phi5 = np.where(f5 > 0.0, phi_knots[k5] + (xf - k5) * (phi_knots[k5 + 1] - phi_knots[k5]), -1.0).astype(np.float32)

    fid_r = np.repeat(np.arange(len(m), dtype=np.int32), m)
    cat_blk = within_cat_stats(fid_r, cat, m, phi5, gk[:, 1], f1, f3, f5)

    fresh = (st_ic == 0).astype(np.float32)
    is_anon = np.repeat((uid == 0).astype(np.float32), m)
    m_log = np.repeat(np.log(m.astype(np.float32)), m)
    h_log = np.repeat(np.log1p(h.astype(np.float32)), m)
    f_z = np.column_stack([feed_z(f1, m), feed_z(f2, m), feed_z(f3, m), feed_z(f4, m), feed_z(f5, m), feed_z(phi5, m)])
    h_z = np.column_stack([feed_z(luo5[:, 0], m), feed_z(cov3[:, 0], m), feed_z(ctx21[:, 0], m), feed_z(ctx21[:, 12], m)])

    parts = [
        f1[:, None], f2[:, None], f3[:, None], f4[:, None], f5[:, None], phi5[:, None],
        (f5 == 0).astype(np.float32)[:, None],
        (np.abs(f5 - 1 / 62) < 1e-4).astype(np.float32)[:, None],
        (np.abs(f5 - 61 / 62) < 1e-4).astype(np.float32)[:, None],
        (f2 == 0).astype(np.float32)[:, None],
        f_z, h_z,
        ctx21, luo5, cov3, xp50[:, None],
        gk, gk_z, cat_blk,
        cat.astype(np.float32)[:, None],
        fresh[:, None], is_anon[:, None], (is_anon * h_log)[:, None],
        m_log[:, None], h_log[:, None],
    ]
    if use_pre2:
        p2 = np.clip(np.nan_to_num(load_col(hfeat_dir / f"traj_enc/{split}_pre2_6.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        parts.extend([p2, feed_z(p2[:, 2], m)[:, None], feed_z(p2[:, 3], m)[:, None]])
    if g16_dir is not None and (g16_dir / f"{split}_g16.npy").exists():
        g16 = np.clip(np.nan_to_num(load_col(g16_dir / f"{split}_g16.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        parts.append(g16)
    X = np.hstack(parts).astype(np.float32)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--gk-dir", type=Path, default=Path("/workspace/avito/runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--use-pre2", type=int, default=0)
    ap.add_argument("--max-feeds", type=int, default=200000)
    ap.add_argument("--out", type=Path, default=Path("runs/v045/standalone_gbdt_s1"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    use_pre2 = bool(a.use_pre2) and (a.hfeat_dir / "traj_enc/train_pre2_6.npy").exists()
    g16_dir = a.g16_dir if a.g16_dir.exists() else None

    feeds_292k = np.load(a.gk_dir / "feeds_292k.npy")
    m_all = np.load(NN / "train/m.npy")
    h_all = np.load(NN / "train/h.npy")
    u_all = np.load(NN / "train/user_id.npy")
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_292 = m_all[feeds_292k]
    co_292 = np.r_[0, np.cumsum(m_292, dtype=np.int64)]

    # Use most recent max_feeds (highest causal coverage & parity!)
    f_idx = np.arange(max(0, len(feeds_292k) - a.max_feeds), len(feeds_292k))
    tr_feeds = feeds_292k[f_idx]
    m_tr, h_tr, u_tr = m_all[tr_feeds], h_all[tr_feeds], u_all[tr_feeds]
    rows_tr = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in tr_feeds])
    ra, rb = int(co_292[f_idx[0]]), int(co_292[f_idx[-1] + 1])
    y_tr = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows_tr], dtype=np.float32)
    gk_tr = np.asarray(np.load(a.gk_dir / "train_gk_ev.npy", mmap_mode="r")[ra:rb])

    print(f"[s1_gbdt] Building X_tr ({len(tr_feeds):,} feeds, {len(rows_tr):,} rows, pre2={use_pre2}, g16={g16_dir is not None})...", flush=True)
    X_tr = build_pure_gbdt_features("train", rows_tr, m_tr, h_tr, u_tr, gk_tr, a.hfeat_dir, g16_dir, phi_knots, use_pre2)
    del gk_tr, rows_tr
    malloc_trim()

    val_m, val_y = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    val_h, val_u = np.load(NN / "val/h.npy"), np.load(NN / "val/user_id.npy")
    test_m, test_h, test_u = np.load(NN / "test/m.npy"), np.load(NN / "test/h.npy"), np.load(NN / "test/user_id.npy")
    X_v = build_pure_gbdt_features("val", None, val_m, val_h, val_u, np.load(a.gk_dir / "val_gk_ev.npy"), a.hfeat_dir, g16_dir, phi_knots, use_pre2)
    X_t = build_pure_gbdt_features("test", None, test_m, test_h, test_u, np.load(a.gk_dir / "test_gk_ev.npy"), a.hfeat_dir, g16_dir, phi_knots, use_pre2)
    print(f"[s1_gbdt] Matrices ready: X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f}GB) X_v={X_v.shape} X_t={X_t.shape} in {time.time()-t0:.1f}s", flush=True)

    fit_v, tune_v, late_v = val_splits(str(NN))
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)

    def report(tag, vp, tp):
        vp_c, tp_c = fc(vp, val_m), fc(tp, test_m)
        nd = ndcg_by_group(val_y, vp_c, val_m, (None,))["ndcg"]
        qa = qsm_loss_np(vp_c, val_y, val_m, val_m > 0)
        ql = qsm_loss_np(vp_c, val_y, val_m, late_v)
        print(
            f"  {tag:18s} | val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[val_m<=30].mean():.5f} "
            f"| QSM={qa:.5f} late={ql:.5f} | par={100*tp_c.std()/vp_c.std():.1f}% pub={100*tp_c[pub_r].std()/vp_c.std():.1f}%",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vp_c)
        np.save(a.out / f"test_{tag}.npy", tp_c)

    # 1. XGBoost GPU Binary + Lossguide (pure Stage-1, zero MuonTabR prior!)
    dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, nthread=16)
    vp_x1 = np.zeros(len(val_y), np.float32)
    tp_x1 = np.zeros(len(X_t), np.float32)
    p1 = dict(
        objective="binary:logistic", tree_method="hist", device=a.device, nthread=16,
        learning_rate=0.04, max_depth=7, min_child_weight=120.0, subsample=0.8,
        colsample_bytree=0.55, reg_lambda=80.0, max_bin=256,
    )
    for sd in (101, 102):
        bst = xgb.train({**p1, "seed": sd}, dtr, num_boost_round=1400)
        vp_x1 += bst.predict(xgb.DMatrix(X_v, nthread=8), output_margin=True) / 2.0
        tp_x1 += bst.predict(xgb.DMatrix(X_t, nthread=8), output_margin=True) / 2.0
        del bst
        malloc_trim()
    report("S1_XGB_d7", vp_x1, tp_x1)

    vp_x2 = np.zeros(len(val_y), np.float32)
    tp_x2 = np.zeros(len(X_t), np.float32)
    p2 = dict(
        objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, nthread=16,
        learning_rate=0.035, max_leaves=63, max_depth=10, min_child_weight=150.0, subsample=0.8,
        colsample_bytree=0.55, reg_lambda=100.0, max_bin=256,
    )
    for sd in (201, 202):
        bst = xgb.train({**p2, "seed": sd}, dtr, num_boost_round=1400)
        vp_x2 += bst.predict(xgb.DMatrix(X_v, nthread=8), output_margin=True) / 2.0
        tp_x2 += bst.predict(xgb.DMatrix(X_t, nthread=8), output_margin=True) / 2.0
        del bst
        malloc_trim()
    del dtr
    malloc_trim()
    report("S1_XGB_lg63", vp_x2, tp_x2)

    # 2. CatBoost GPU QuerySoftMax d7 (pure listwise GBDT Stage-1!)
    gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
    gid_v = np.repeat(np.arange(len(val_m), dtype=np.int32), val_m)
    gid_t = np.repeat(np.arange(len(test_m), dtype=np.int32), test_m)
    pool_tr = Pool(X_tr, label=y_tr, group_id=gid_tr)
    pool_v = Pool(X_v, group_id=gid_v)
    pool_t = Pool(X_t, group_id=gid_t)
    vp_cb = np.zeros(len(val_y), np.float32)
    tp_cb = np.zeros(len(X_t), np.float32)
    for sd in (301, 302):
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=2200, learning_rate=0.055, depth=7,
            l2_leaf_reg=40.0, task_type="GPU" if a.device == "cuda" else "CPU",
            border_count=128, random_seed=sd, verbose=500,
        )
        cb.fit(pool_tr)
        vp_cb += cb.predict(pool_v).astype(np.float32) / 2.0
        tp_cb += cb.predict(pool_t).astype(np.float32) / 2.0
        del cb
        malloc_trim()
    report("S1_CB_QSM_d7", vp_cb, tp_cb)

    v_ens = 0.25 * fc(vp_x1, val_m) / fc(vp_x1, val_m).std() + 0.25 * fc(vp_x2, val_m) / fc(vp_x2, val_m).std() + 0.50 * fc(vp_cb, val_m) / fc(vp_cb, val_m).std()
    t_ens = 0.25 * fc(tp_x1, test_m) / fc(vp_x1, val_m).std() + 0.25 * fc(tp_x2, test_m) / fc(vp_x2, val_m).std() + 0.50 * fc(tp_cb, test_m) / fc(vp_cb, val_m).std()
    report("S1_GBDT_ENS3", v_ens, t_ens)
    print(f"[s1_gbdt] DONE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
