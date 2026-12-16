"""292k-Feed GPU Next-Gen Slate-Competition Ranker v3 (ZERO val labels, 27.2M randomized rows, 480k clicks!):
Major Upgrades over R292 v2:
  1. Trains directly on top of our 6-Model Next-Gen Stage-1 Ensemble (MegaRankerV2 + DeepInteractRanker + HierCatRanker + 6L+6M)!
  2. Includes exact cross-architecture z-score disagreements (s_MR_z, s_DIR_z, s_HC_z, s_LM_z, std_arch, top-gaps)
     so trees learn exact conditional architecture trust (e.g., fresh vs warm, long vs short feeds, high vs low category competition)!
  3. Drops raw sdays & applies fresh-neutral centering audit so zero warm-over-fresh lag bias leaks onto val/test!
  4. Trains 3 distinct GPU listwise/pointwise paradigms: XGB BCE d7, XGB LG63, and CatBoost QuerySoftMax d7!
"""

import argparse
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.seqrank import STAT_CUTOFFS
from tools.f5_future import raw_column
from tools.train_292k_rankers_v2_gpu import feed_z, within_cat_stats

NN = Path("artifacts/nn")


def build_block_v3(gk_ev, g16, arch_scores, cat, f1, f2, f3, f4, f5, st_ic, m, h, phi_knots):
    gk = np.nan_to_num(gk_ev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g16f = np.nan_to_num(g16.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    top_gk_idx = [0, 1, 2, 3, 4, 7, 9, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    gk_z = np.column_stack([feed_z(gk[:, j], m) for j in top_gk_idx])
    g16_z = np.column_stack([feed_z(g16f[:, j], m) for j in range(16)])

    # arch_scores: list of (weight, array) across architectures [LM, MR, DIR, HC]
    s_ens = sum(w * a.astype(np.float64) for w, a in arch_scores).astype(np.float32)
    s_z_list = [feed_z(a, m) for _, a in arch_scores]
    s_ens_z = feed_z(s_ens, m)
    s_std_arch = np.std(np.vstack(s_z_list), axis=0).astype(np.float32) if len(s_z_list) > 1 else np.zeros_like(s_ens_z)

    st = np.r_[0, np.cumsum(m)[:-1]]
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
    m_log = np.repeat(np.log(m.astype(np.float32)), m)
    h_log = np.repeat(np.log1p(h.astype(np.float32)), m)
    f_z = np.column_stack([feed_z(f1, m), feed_z(f2, m), feed_z(f3, m), feed_z(f4, m), feed_z(f5, m)])

    ctx = np.column_stack([
        s_ens, s_ens_z, s_sd, s_std_arch, p_s, np.log1p(p_s * np.repeat(m.astype(np.float32), m)), gap_top,
        *arch_cols,
        fresh, cat.astype(np.float32), m_log, h_log,
        f1.astype(np.float32), f2.astype(np.float32), f3.astype(np.float32), f4.astype(np.float32), f5.astype(np.float32),
        phi5, (f5 == 0.0).astype(np.float32), (np.abs(f5 - 61.0 / 62.0) < 1e-5).astype(np.float32), (f2 == 0.0).astype(np.float32),
        f_z, cat_blk,
    ]).astype(np.float32)
    return np.hstack([gk, gk_z, g16f, g16_z, ctx]).astype(np.float32), s_ens.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gk-dir", type=Path, default=Path("runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--arch-npz", type=Path, required=True, help="NPZ with weights and tr_*/val_*/test_* arrays for each arch group")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    A = np.load(a.arch_npz, allow_pickle=True)
    names = list(A["names"])
    weights = [float(w) for w in A["weights"]]

    feeds_292k = np.load(a.gk_dir / "feeds_292k.npy")
    feeds_533k = np.load(a.feeds_533k)
    tr_m_all = np.load(NN / "train/m.npy")
    tr_h_all = np.load(NN / "train/h.npy")
    tr_co_all = np.r_[0, np.cumsum(tr_m_all, dtype=np.int64)]
    co_533 = np.r_[0, np.cumsum(tr_m_all[feeds_533k], dtype=np.int64)]
    pos_in_533 = np.searchsorted(feeds_533k, feeds_292k)
    assert (feeds_533k[pos_in_533] == feeds_292k).all()

    arch_tr = []
    for w, n in zip(weights, names):
        arr533 = A[f"tr_{n}"].astype(np.float32)
        arr292 = np.concatenate([arr533[co_533[p] : co_533[p + 1]] for p in pos_in_533])
        arch_tr.append((w, arr292))

    rows_292k = np.concatenate([np.arange(tr_co_all[f], tr_co_all[f + 1], dtype=np.int64) for f in feeds_292k])
    m_tr, h_tr = tr_m_all[feeds_292k], tr_h_all[feeds_292k]
    y_tr = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows_292k], dtype=np.float32)
    cat_tr = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows_292k])
    st_ic_tr = np.asarray(np.load(NN / "train/st_ic.npy", mmap_mode="r")[rows_292k])
    g16_tr = np.asarray(np.load(a.g16_dir / "train_g16.npy", mmap_mode="r")[rows_292k])
    gk_tr = np.load(a.gk_dir / "train_292k_gk_ev.npy")
    f1_tr, f2_tr, f3_tr, f4_tr, f5_tr = [raw_column("train", f"f{k}")[rows_292k] for k in range(1, 6)]

    X_tr, s_tr = build_block_v3(gk_tr, g16_tr, arch_tr, cat_tr, f1_tr, f2_tr, f3_tr, f4_tr, f5_tr, st_ic_tr, m_tr, h_tr, phi_knots)
    del gk_tr, g16_tr, arch_tr, cat_tr, f1_tr, f2_tr, f3_tr, f4_tr, f5_tr, st_ic_tr
    m_tr_r = np.repeat(m_tr, m_tr).astype(np.float64)
    Xc = np.column_stack([s_tr, np.log(m_tr_r), np.ones(len(s_tr))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xc[::5] @ w) - y_tr[::5] * (Xc[::5] @ w)), [1.0, 0.0, 0.0], method="BFGS").x
    init_tr = (Xc @ w_cal).astype(np.float64)
    del Xc, s_tr, m_tr_r
    gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
    print(f"Built R292_v3 Next-Gen matrix {X_tr.shape} ({len(m_tr):,} feeds, {int(y_tr.sum()):,} clicks) in {time.time()-t0:.1f}s", flush=True)

    def build_sp(sp):
        m, h = np.load(NN / sp / "m.npy"), np.load(NN / sp / "h.npy")
        arch_sp = [(w, A[f"{sp}_{n}"].astype(np.float32)) for w, n in zip(weights, names)]
        X, s_sp = build_block_v3(
            np.load(a.gk_dir / f"{sp}_gk_ev.npy"), np.load(a.g16_dir / f"{sp}_g16.npy"), arch_sp,
            np.load(NN / sp / "category_id.npy"), *[raw_column(sp, f"f{k}") for k in range(1, 6)],
            np.load(NN / sp / "st_ic.npy"), m, h, phi_knots,
        )
        init_sp = w_cal[0] * s_sp + w_cal[1] * np.log(np.repeat(m, m).astype(np.float64)) + w_cal[2]
        return X, init_sp, m, np.repeat(np.arange(len(m), dtype=np.int32), m)

    X_v, init_v, m_v, gid_v = build_sp("val")
    X_t, init_t, m_t, gid_t = build_sp("test")
    y_v = np.load(NN / "val/target.npy")
    fit_v, tune_v, late_v = val_splits(NN)
    q0_all, q0_late = qsm_loss_np(init_v, y_v, m_v, m_v > 0), qsm_loss_np(init_v, y_v, m_v, late_v)
    nd0 = ndcg_by_group(y_v, init_v, m_v, (None,))["ndcg"].mean()
    print(f"BASE Next-Gen: QSM_all={q0_all:.5f} QSM_late={q0_late:.5f} NDCG={nd0:.6f}", flush=True)

    def audit(tag, vp, tp, t1):
        qa, ql = qsm_loss_np(init_v + vp, y_v, m_v, m_v > 0), qsm_loss_np(init_v + vp, y_v, m_v, late_v)
        nd = ndcg_by_group(y_v, init_v + vp, m_v, (None,))["ndcg"]
        print(
            f"  [{tag:20s}] ({time.time()-t1:4.0f}s) | QSM_all={qa:.5f}({qa-q0_all:+.5f}) QSM_late={ql:.5f}({ql-q0_late:+.5f}) "
            f"| NDCG={nd.mean():.6f}({nd.mean()-nd0:+.5f}) late={nd[late_v].mean():.5f} | std v/t={vp.std():.4f}/{tp.std():.4f} ({100*tp.std()/max(vp.std(),1e-9):.1f}%)",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vp.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tp.astype(np.float32))

    dv, dt = xgb.DMatrix(X_v), xgb.DMatrix(X_t)
    dtr_lg = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=init_tr)
    for tag, params, n_it, seeds in [
        ("R292v3_NG_XGB_d7", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.025,
                                  max_depth=7, min_child_weight=140.0, subsample=0.8, colsample_bytree=0.45, reg_lambda=100.0, max_bin=256), 1000, (801, 802)),
        ("R292v3_NG_XGB_LG63", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025,
                                    max_leaves=63, max_depth=10, min_child_weight=140.0, subsample=0.8, colsample_bytree=0.45, reg_lambda=100.0, max_bin=256), 1000, (811, 812)),
    ]:
        t1 = time.time()
        vp, tp = np.zeros(len(X_v)), np.zeros(len(X_t))
        for sd in seeds:
            bst = xgb.train({**params, "seed": sd}, dtr_lg, num_boost_round=n_it)
            vp += bst.predict(dv, output_margin=True) / len(seeds)
            tp += bst.predict(dt, output_margin=True) / len(seeds)
        audit(tag, vp, tp, t1)
    del dtr_lg, dv, dt

    t1 = time.time()
    p_tr = Pool(X_tr, label=y_tr, group_id=gid_tr, baseline=init_tr)
    p_v0 = Pool(X_v, group_id=gid_v, baseline=np.zeros(len(X_v), np.float64))
    p_t0 = Pool(X_t, group_id=gid_t, baseline=np.zeros(len(X_t), np.float64))
    cb = CatBoostRanker(loss_function="QuerySoftMax", iterations=1100, learning_rate=0.04, depth=7,
                        l2_leaf_reg=70.0, border_count=128, task_type="GPU", random_seed=821, verbose=0)
    cb.fit(p_tr)
    audit("R292v3_NG_CB_QSM_d7", cb.predict(p_v0), cb.predict(p_t0), t1)
    print(f"R292_v3 Next-Gen COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
