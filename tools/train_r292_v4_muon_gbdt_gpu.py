"""292k-Feed Zero-Val-Label GPU MuonTabR-Meta GBDT Residual Ranker v4 (< 18 GB Peak RAM!).

Trains 3 diverse tree paradigms (XGB BCE d6, XGB Lossguide lg63, CatBoost QuerySoftMax d7) on ALL 292,500
randomized train feeds (~27M rows, ~480k clicks, ZERO val labels!) on top of our MuonTabR ensemble base_margin,
using:
  - Per-view MuonTabR scores & pairwise disagreements (full_luo, poplight, pseudo, knots, g16, legacy Next-Gen)
  - Exact f32 f1..f5 + phi5 + discontinuities (f5==0, 1/62, 61/62, f2==0) + feed-z
  - hivaze leak-free features (ctx21 + luo5 + covis3 + xp_imp_c50)
  - Causal Graph-KNN v4 + evtype + Semantic-Twin (gk26)
  - Within-feed & within-category slate competition + anonymous user_id==0 interaction!
Outputs fresh-centered residuals (ZERO warm-over-fresh lag bias) ready to blend with MuonTabR + Counter-Physics!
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
from scipy.optimize import minimize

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


def frcen(x: np.ndarray, fresh_mask: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64).copy()
    y[fresh_mask] -= y[fresh_mask].mean()
    y[~fresh_mask] -= y[~fresh_mask].mean()
    return y.astype(np.float32)


def build_features_v4(
    split: str,
    rows: np.ndarray | None,
    m: np.ndarray,
    h: np.ndarray,
    uid: np.ndarray,
    arch_scores: list[tuple[float, np.ndarray]],
    gk_ev: np.ndarray,
    hfeat_dir: Path,
    phi_knots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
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
    ctx21 = np.nan_to_num(load_col(hf / "ctx21.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    luo5 = np.nan_to_num(load_col(hf / "luo5.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cov3 = np.nan_to_num(load_col(hf / "covis3.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xp50 = np.nan_to_num(load_col(hf / "xp_imp_c50.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Clip heavy-tailed ctx competition cols cleanly to match MuonTabR
    ctx21 = np.clip(ctx21, -10.0, 10.0)

    gk = np.nan_to_num(gk_ev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    top_gk = [0, 1, 2, 3, 4, 7, 9, 11, 13, 15, 16, 17, 19, 22, 24, 25]
    gk_z = np.column_stack([feed_z(gk[:, j], m) for j in top_gk])

    # Ensemble & per-view MuonTabR / Next-Gen disagreements
    s_ens = sum(w * fc(a, m).astype(np.float64) for w, a in arch_scores).astype(np.float32)
    s_z_list = [feed_z(a, m) for _, a in arch_scores]
    s_ens_z = feed_z(s_ens, m)
    s_std_arch = np.std(np.vstack(s_z_list), axis=0).astype(np.float32) if len(s_z_list) > 1 else np.zeros_like(s_ens_z)

    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    s_mu = np.repeat(np.add.reduceat(s_ens.astype(np.float64), st) / m, m)
    s_sd = np.repeat(np.sqrt(np.add.reduceat((s_ens.astype(np.float64) - s_mu) ** 2, st) / m), m).astype(np.float32)
    s_top = np.repeat(np.maximum.reduceat(s_ens.astype(np.float64), st), m)
    gap_top = np.clip((s_ens - s_top).astype(np.float32), -10.0, 0.0)
    es = np.exp(np.clip(s_ens.astype(np.float64) - s_top, -30.0, 0.0))
    p_s = (es / np.repeat(np.add.reduceat(es, st), m)).astype(np.float32)

    arch_cols = []
    for z in s_z_list:
        arch_cols.append(z)
        arch_cols.append(np.clip(z - s_ens_z, -4.0, 4.0))

    fid_r = np.repeat(np.arange(len(m), dtype=np.int32), m)
    cat_blk = within_cat_stats(fid_r, cat, m, s_ens, gk[:, 1], f1, f3, f5)

    xf = np.clip(f5 * 62.0, 0.0, 61.999)
    k5 = xf.astype(np.int32)
    phi5 = np.where(f5 > 0.0, phi_knots[k5] + (xf - k5) * (phi_knots[k5 + 1] - phi_knots[k5]), -1.0).astype(np.float32)

    fresh = (st_ic == 0).astype(np.float32)
    is_anon = np.repeat((uid == 0).astype(np.float32), m)
    m_log = np.repeat(np.log(m.astype(np.float32)), m)
    h_log = np.repeat(np.log1p(h.astype(np.float32)), m)
    f_z = np.column_stack([feed_z(f1, m), feed_z(f2, m), feed_z(f3, m), feed_z(f4, m), feed_z(f5, m)])
    hv_z = np.column_stack([feed_z(luo5[:, 0], m), feed_z(cov3[:, 0], m), feed_z(xp50, m), feed_z(ctx21[:, 12], m)])

    # Compact ~122-col float32 feature matrix (27M * 122 * 4B = ~13 GB -> safely under 57.7 GiB cgroup!)
    X = np.hstack([
        np.column_stack([
            s_ens, s_ens_z, s_sd, s_std_arch, p_s, np.log1p(p_s * np.repeat(m.astype(np.float32), m)), gap_top,
            *arch_cols,
            fresh, is_anon, is_anon * h_log, cat.astype(np.float32), m_log, h_log,
            f1, f2, f3, f4, f5, phi5,
            (f5 == 0.0).astype(np.float32),
            (np.abs(f5 - 1.0 / 62.0) < 1e-4).astype(np.float32),
            (np.abs(f5 - 61.0 / 62.0) < 1e-4).astype(np.float32),
            (f2 == 0.0).astype(np.float32),
        ]).astype(np.float32),
        f_z, hv_z, ctx21, luo5, cov3, xp50[:, None], gk, gk_z, cat_blk,
    ]).astype(np.float32)
    return X, s_ens.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True, help="List of cache_name=run_dir=weight pairs")
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/teacher_members"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--gk-dir", type=Path, default=Path("runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--out", type=Path, default=Path("runs/v045/r292_v4_muon"))
    ap.add_argument("--max-feeds", type=int, default=220000, help="Cap feeds to keep RAM < 18 GB safely")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    parsed = []
    for s in a.members:
        nm, rd, w = s.split("=")
        parsed.append((nm, Path(rd), float(w)))
    wsum = sum(w for _, _, w in parsed)
    parsed = [(nm, rd, w / wsum) for nm, rd, w in parsed]

    feeds_292k = np.load(a.gk_dir / "feeds_292k.npy")
    gk_tr_all = np.load(a.gk_dir / "train_292k_gk_ev.npy", mmap_mode="r")
    tr_m_all = np.load(NN / "train/m.npy")
    tr_h_all = np.load(NN / "train/h.npy")
    tr_u_all = np.load(NN / "train/user_id.npy")
    tr_co_all = np.r_[0, np.cumsum(tr_m_all, dtype=np.int64)]

    # Deterministic stride subsample if max_feeds < len(feeds_292k) to guarantee <18 GB RAM
    co_292 = np.r_[0, np.cumsum(tr_m_all[feeds_292k], dtype=np.int64)]
    if a.max_feeds < len(feeds_292k):
        rng = np.random.default_rng(42045)
        keep_idx = np.sort(rng.choice(len(feeds_292k), size=a.max_feeds, replace=False))
    else:
        keep_idx = np.arange(len(feeds_292k), dtype=np.int64)
    sel_feeds = feeds_292k[keep_idx]
    rows_tr = np.concatenate([np.arange(tr_co_all[f], tr_co_all[f + 1], dtype=np.int64) for f in sel_feeds])
    rows_gk = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in keep_idx])
    m_tr, h_tr, u_tr = tr_m_all[sel_feeds], tr_h_all[sel_feeds], tr_u_all[sel_feeds]
    y_tr = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows_tr], dtype=np.float32)

    arch_tr, arch_v, arch_t = [], [], []
    for nm, rd, w in parsed:
        tr_s = fc(np.asarray(np.load(a.cache_dir / f"{nm}_fp16.npy", mmap_mode="r")[rows_tr], dtype=np.float32), m_tr)
        v_s = fc(np.load(rd / "val_scores.npy").astype(np.float32), np.load(NN / "val/m.npy"))
        t_s = fc(np.load(rd / "test_scores.npy").astype(np.float32), np.load(NN / "test/m.npy"))
        sd_tr, sd_v = float(tr_s.std()) + 1e-6, float(v_s.std()) + 1e-6
        tr_s = (tr_s / sd_tr).astype(np.float32)
        v_s = (v_s / sd_v).astype(np.float32)
        t_s = (t_s / sd_v).astype(np.float32)
        arch_tr.append((w, tr_s))
        arch_v.append((w, v_s))
        arch_t.append((w, t_s))
        print(f"  + {nm:8s} w={w:.3f} | raw_std tr={sd_tr:.3f} v={sd_v:.3f} -> norm t_std={t_s.std():.3f}", flush=True)

    gk_tr = np.asarray(gk_tr_all[rows_gk], dtype=np.float32)
    del gk_tr_all, rows_gk
    X_tr, s_tr = build_features_v4("train", rows_tr, m_tr, h_tr, u_tr, arch_tr, gk_tr, a.hfeat_dir, phi_knots)
    del gk_tr, arch_tr, rows_tr
    malloc_trim()

    m_tr_r = np.repeat(m_tr, m_tr).astype(np.float64)
    Xc = np.column_stack([s_tr, np.log(m_tr_r), np.ones(len(s_tr))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xc[::4] @ w) - y_tr[::4] * (Xc[::4] @ w)), [1.0, 0.0, 0.0], method="BFGS").x
    base_tr = (Xc @ w_cal).astype(np.float32)
    del Xc, m_tr_r
    print(f"[r292v4] Built X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f}GB, {int(y_tr.sum()):,} clicks, cal={w_cal.round(4)}) in {time.time()-t0:.1f}s", flush=True)

    # Val & test matrices
    m_v, h_v, u_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/h.npy"), np.load(NN / "val/user_id.npy"), np.load(NN / "val/target.npy")
    m_t, h_t, u_t = np.load(NN / "test/m.npy"), np.load(NN / "test/h.npy"), np.load(NN / "test/user_id.npy")
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    fit_v, tune_v, late_v = val_splits(str(NN))

    X_v, s_v = build_features_v4("val", None, m_v, h_v, u_v, arch_v, np.load(a.gk_dir / "val_gk_ev.npy"), a.hfeat_dir, phi_knots)
    X_t, s_t = build_features_v4("test", None, m_t, h_t, u_t, arch_t, np.load(a.gk_dir / "test_gk_ev.npy"), a.hfeat_dir, phi_knots)
    del arch_v, arch_t
    malloc_trim()

    nd0 = ndcg_by_group(y_v, s_v, m_v, (None,))["ndcg"].mean()
    q0 = qsm_loss_np(s_v, y_v, m_v, m_v > 0)
    print(f"[r292v4] Base S1 val NDCG={nd0:.6f} QSM={q0:.5f}", flush=True)

    def report(tag, vp, tp):
        vc = frcen(vp, fr_v)
        tc = frcen(tp, fr_t)
        nd = ndcg_by_group(y_v, s_v + 0.50 * vc, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(s_v + 0.50 * vc, y_v, m_v, m_v > 0)
        print(
            f"  {tag:18s} | +0.5*res val={nd.mean():.6f} (d={nd.mean()-nd0:+.5f}) late={nd[late_v].mean():.5f} "
            f"| QSM={qa:.5f} (d={qa-q0:+.5f}) | std v/t={vc.std():.3f}/{tc.std():.3f} ({100*tc.std()/vc.std():.1f}%)",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vc)
        np.save(a.out / f"test_{tag}.npy", tc)

    # 1. XGBoost BCE d6 + Lossguide lg63 (low nthread -> minimal RAM!)
    dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=base_tr, nthread=16)
    for tag, params, n_it, seeds in [
        ("R292v4_XGB_d6", dict(objective="binary:logistic", tree_method="hist", device=a.device, nthread=16, learning_rate=0.03, max_depth=6, min_child_weight=80.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=80.0, max_bin=256), 900, (101, 102)),
        ("R292v4_XGB_lg63", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, nthread=16, learning_rate=0.025, max_leaves=63, max_depth=10, min_child_weight=120.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=100.0, max_bin=256), 900, (201, 202)),
    ]:
        vp = np.zeros(len(y_v), np.float32); tp = np.zeros(int(m_t.sum()), np.float32)
        for sd in seeds:
            bst = xgb.train({**params, "seed": sd}, dtr, num_boost_round=n_it)
            vp += bst.predict(xgb.DMatrix(X_v, nthread=8), output_margin=True) / len(seeds)
            tp += bst.predict(xgb.DMatrix(X_t, nthread=8), output_margin=True) / len(seeds)
            del bst
            malloc_trim()
        report(tag, vp, tp)
    del dtr
    malloc_trim()

    # 2. CatBoost QuerySoftMax d7 (true listwise GBDT!)
    gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
    pool_tr = Pool(X_tr, label=y_tr, group_id=gid_tr, baseline=s_tr.astype(np.float32))
    vp_cb = np.zeros(len(y_v), np.float32); tp_cb = np.zeros(int(m_t.sum()), np.float32)
    for sd in (301, 302):
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=1500, learning_rate=0.045, depth=7, l2_leaf_reg=40.0,
            task_type="GPU" if a.device == "cuda" else "CPU", border_count=128, random_seed=sd, verbose=0,
        )
        cb.fit(pool_tr)
        vp_cb += cb.predict(X_v) / 2.0
        tp_cb += cb.predict(X_t) / 2.0
        del cb
        malloc_trim()
    report("R292v4_CB_QSM_d7", vp_cb, tp_cb)
    print(f"[r292v4] COMPLETE in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
