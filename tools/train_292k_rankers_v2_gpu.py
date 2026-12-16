"""292k-Feed GPU Listwise Slate-Competition Ranker v2 (ZERO val labels, 27.2M randomized rows, 479,869 clicks!):
Adds the HUGE missing feature families over R292 v1:
  1. Separate L6 & M6 ensemble scores + L-vs-M disagreement (sL_z - sM_z) + exact top-1/top-2 slate margin!
  2. Exact Within-Category Slate Competition (cat_share, cat_s_gap = s - max_in_cat, cat_s_diff, cat_b90_gap, cat_f1/f3/f5_diff, same_f2_share)!
  3. Exact float32 f5 linearized phi(f5) + cold/cap indicators + cross interactions!
  4. New listwise paradigm: GPU XGBoost rank:ndcg (LambdaMART!) + GPU XGBoost LG63 v2 + GPU CatBoost QuerySoftMax d7 v2!
Audits BOTH high-SNR QuerySoftMax loss AND NDCG across ALL 4 val splits (fit/tune/late/llong) + val/test std parity!
"""

import argparse
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import STAT_CUTOFFS
from tools.f5_future import fit_init, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")


def feed_z(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((x64 - mu) ** 2, st) / m), m) + 1e-6
    return np.clip((x64 - mu) / sd, -5.0, 5.0).astype(np.float32)


def within_cat_stats(fid_r, cat_r, m, s6, b90, f1, f3, f5):
    """Blazing-fast vectorized within-(feed, category) aggregates over 27M rows using 64-bit sort/reduceat!"""
    key = fid_r.astype(np.int64) * 128 + cat_r.astype(np.int64)
    ord_k = np.argsort(key, kind="mergesort")
    ks = key[ord_k]
    brk = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    cnt_g = np.diff(np.r_[brk, len(ks)])
    inv = np.empty_like(ord_k)
    inv[ord_k] = np.arange(len(ks))

    def grp_mean(arr):
        a = arr[ord_k].astype(np.float64)
        mu = np.repeat(np.add.reduceat(a, brk) / cnt_g, cnt_g)
        return mu[inv].astype(np.float32)

    def grp_max(arr):
        a = arr[ord_k].astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(a, brk), cnt_g)
        return mx[inv].astype(np.float32)

    m_r = np.repeat(m.astype(np.float32), m)
    c_cnt = np.repeat(cnt_g.astype(np.float32), cnt_g)[inv]
    c_share = c_cnt / m_r
    c_s_max = grp_max(s6)
    c_s_mean = grp_mean(s6)
    c_b90_max = grp_max(b90)
    c_f1_mean = grp_mean(f1)
    c_f3_mean = grp_mean(f3)
    c_f5_mean = grp_mean(f5)
    return np.column_stack([
        np.log1p(c_cnt),
        c_share,
        np.clip(s6 - c_s_max, -8.0, 0.0),
        np.clip(s6 - c_s_mean, -5.0, 5.0),
        np.clip(b90 - c_b90_max, -6.0, 0.0),
        f1 - c_f1_mean,
        f3 - c_f3_mean,
        f5 - c_f5_mean,
    ]).astype(np.float32)


def build_feature_block_v2(gk_ev, g16, sL, sM, cat, f1, f2, f3, f4, f5, st_ic, m, h, sdays_f, phi_knots):
    gk = np.nan_to_num(gk_ev.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g16f = np.nan_to_num(g16.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    top_gk_idx = [0, 1, 2, 3, 4, 7, 9, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    gk_z = np.column_stack([feed_z(gk[:, j], m) for j in top_gk_idx])
    g16_z = np.column_stack([feed_z(g16f[:, j], m) for j in range(16)])

    s6 = (0.55 * sL + 0.45 * sM).astype(np.float32)
    s6_z = feed_z(s6, m)
    sL_z = feed_z(sL, m)
    sM_z = feed_z(sM, m)
    s_diff = np.clip(sL_z - sM_z, -4.0, 4.0)

    st = np.r_[0, np.cumsum(m)[:-1]]
    s_mu = np.repeat(np.add.reduceat(s6.astype(np.float64), st) / m, m)
    s_sd = np.repeat(np.sqrt(np.add.reduceat((s6.astype(np.float64) - s_mu) ** 2, st) / m), m).astype(np.float32)
    s_top = np.repeat(np.maximum.reduceat(s6.astype(np.float64), st), m)
    gap_top = np.clip((s6 - s_top).astype(np.float32), -10.0, 0.0)
    # Softmax share of s6 within feed (captures exact competition & feed sharpness!)
    es = np.exp(np.clip(s6.astype(np.float64) - s_top, -30.0, 0.0))
    p_s6 = (es / np.repeat(np.add.reduceat(es, st), m)).astype(np.float32)
    sL_top = np.repeat(np.maximum.reduceat(sL.astype(np.float64), st), m)
    sM_top = np.repeat(np.maximum.reduceat(sM.astype(np.float64), st), m)
    gap_L = np.clip((sL - sL_top).astype(np.float32), -10.0, 0.0)
    gap_M = np.clip((sM - sM_top).astype(np.float32), -10.0, 0.0)

    # Exact within-category slate competition (8 cols!)
    fid_r = np.repeat(np.arange(len(m), dtype=np.int32), m)
    cat_blk = within_cat_stats(fid_r, cat, m, s6, gk[:, 1], f1, f3, f5)

    # Exact f5 linearized phi(f5) & boundaries
    xf = np.clip(f5 * 62.0, 0.0, 61.999)
    k5 = xf.astype(np.int32)
    phi5 = np.where(f5 > 0.0, phi_knots[k5] + (xf - k5) * (phi_knots[k5 + 1] - phi_knots[k5]), -1.0).astype(np.float32)

    fresh = (st_ic == 0).astype(np.float32)
    m_log = np.repeat(np.log(m.astype(np.float32)), m)
    h_log = np.repeat(np.log1p(h.astype(np.float32)), m)
    sd_r = np.repeat((sdays_f / 14.0).astype(np.float32), m)

    f_z = np.column_stack([feed_z(f1, m), feed_z(f2, m), feed_z(f3, m), feed_z(f4, m), feed_z(f5, m)])
    ctx = np.column_stack([
        s6, s6_z, sL_z, sM_z, s_diff, s_sd, p_s6, np.log1p(p_s6 * np.repeat(m.astype(np.float32), m)),
        gap_top, gap_L, gap_M,
        fresh, cat.astype(np.float32), m_log, h_log, sd_r,
        f1.astype(np.float32), f2.astype(np.float32), f3.astype(np.float32), f4.astype(np.float32), f5.astype(np.float32),
        phi5, (f5 == 0.0).astype(np.float32), (np.abs(f5 - 61.0 / 62.0) < 1e-5).astype(np.float32), (f2 == 0.0).astype(np.float32),
        f_z,
        cat_blk,
    ]).astype(np.float32)
    return np.hstack([gk, gk_z, g16f, g16_z, ctx]).astype(np.float32)


def qsm_loss(scores, y, m, mask):
    st = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.add.reduceat(y, st)
    ok = mask & (pos > 0)
    rm = np.repeat(ok, m)
    sf = scores[rm].astype(np.float64); yf = y[rm].astype(np.float64); mf = m[ok]
    stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf)
    mx = np.repeat(np.maximum.reduceat(sf, stf), mf)
    sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gk-dir", type=Path, default=Path("runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--scores-dir", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--out", type=Path, default=Path("runs/v042/rankers_292k_v2"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    feeds_292k = np.load(a.gk_dir / "feeds_292k.npy")
    feeds_533k = np.load(a.scores_dir / "feeds_533k.npy")
    sL_533k = np.load(a.scores_dir / "L6_533k.npy").astype(np.float32)
    sM_533k = np.load(a.scores_dir / "M6_533k.npy").astype(np.float32)

    tr_m_all = np.load(NN / "train/m.npy")
    tr_h_all = np.load(NN / "train/h.npy")
    tr_ts_all = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_co_all = np.r_[0, np.cumsum(tr_m_all, dtype=np.int64)]

    co_533 = np.r_[0, np.cumsum(tr_m_all[feeds_533k], dtype=np.int64)]
    pos_in_533 = np.searchsorted(feeds_533k, feeds_292k)
    assert (feeds_533k[pos_in_533] == feeds_292k).all()

    sL_tr = np.concatenate([sL_533k[co_533[p] : co_533[p + 1]] for p in pos_in_533])
    sM_tr = np.concatenate([sM_533k[co_533[p] : co_533[p + 1]] for p in pos_in_533])
    del sL_533k, sM_533k
    s_tr = 0.55 * sL_tr.astype(np.float64) + 0.45 * sM_tr.astype(np.float64)
    rows_292k = np.concatenate([np.arange(tr_co_all[f], tr_co_all[f + 1], dtype=np.int64) for f in feeds_292k])
    m_tr = tr_m_all[feeds_292k]
    h_tr = tr_h_all[feeds_292k]
    sdays_tr = np.where(tr_ts_all[feeds_292k] <= STAT_CUTOFFS[1], 5.0, 10.0).astype(np.float32)

    y_tr = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows_292k], dtype=np.float32)
    cat_tr = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows_292k])
    st_ic_tr = np.asarray(np.load(NN / "train/st_ic.npy", mmap_mode="r")[rows_292k])
    g16_tr = np.asarray(np.load(a.g16_dir / "train_g16.npy", mmap_mode="r")[rows_292k])
    gk_tr = np.load(a.gk_dir / "train_292k_gk_ev.npy")
    f1_tr, f2_tr, f3_tr, f4_tr, f5_tr = [raw_column("train", f"f{k}")[rows_292k] for k in range(1, 6)]

    m_tr_r = np.repeat(m_tr, m_tr).astype(np.float64)
    Xc = np.column_stack([s_tr, np.log(m_tr_r), np.ones(len(s_tr))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xc[::5] @ w) - y_tr[::5] * (Xc[::5] @ w)), [1.0, 0.05, 0.0], method="BFGS").x
    init_tr = (Xc @ w_cal).astype(np.float64)
    del Xc, s_tr, m_tr_r

    X_tr = build_feature_block_v2(gk_tr, g16_tr, sL_tr, sM_tr, cat_tr, f1_tr, f2_tr, f3_tr, f4_tr, f5_tr, st_ic_tr, m_tr, h_tr, sdays_tr, phi_knots)
    del gk_tr, g16_tr, sL_tr, sM_tr, cat_tr, f1_tr, f2_tr, f3_tr, f4_tr, f5_tr, st_ic_tr
    gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
    print(f"Built 292k v2 matrix {X_tr.shape} ({len(m_tr):,} feeds, {int(y_tr.sum()):,} clicks!) in {time.time()-t0:.1f}s", flush=True)

    def build_sp(sp):
        m = np.load(NN / sp / "m.npy")
        h = np.load(NN / sp / "h.npy")
        sL = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{sp}_scores.npy").astype(np.float32) for i in range(1, 7)], axis=0)
        sM = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{sp}_scores.npy").astype(np.float32) for i in range(4, 10)], axis=0)
        s6 = 0.55 * sL.astype(np.float64) + 0.45 * sM.astype(np.float64)
        init_sp = w_cal[0] * s6 + w_cal[1] * np.log(np.repeat(m, m).astype(np.float64)) + w_cal[2]
        X = build_feature_block_v2(
            np.load(a.gk_dir / f"{sp}_gk_ev.npy"), np.load(a.g16_dir / f"{sp}_g16.npy"),
            sL, sM, np.load(NN / sp / "category_id.npy"),
            *[raw_column(sp, f"f{k}") for k in range(1, 6)],
            np.load(NN / sp / "st_ic.npy"), m, h, np.full(len(m), 14.0, np.float32), phi_knots,
        )
        return X, init_sp, m, np.repeat(np.arange(len(m), dtype=np.int32), m)

    X_v, init_v, m_v, gid_v = build_sp("val")
    X_t, init_t, m_t, gid_t = build_sp("test")
    y_v = np.load(NN / "val/target.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    q0_all = qsm_loss(init_v, y_v, m_v, m_v > 0)
    q0_late = qsm_loss(init_v, y_v, m_v, late_v)
    nd0 = ndcg_by_group(y_v, init_v, m_v, (None,))["ndcg"].mean()
    print(f"BASE 6L+6M: QSM_all={q0_all:.5f} QSM_late={q0_late:.5f} NDCG={nd0:.6f}", flush=True)

    def audit(tag, vp, tp, t1):
        qa = qsm_loss(init_v + vp, y_v, m_v, m_v > 0)
        ql = qsm_loss(init_v + vp, y_v, m_v, late_v)
        nd = ndcg_by_group(y_v, init_v + vp, m_v, (None,))["ndcg"]
        print(
            f"  [{tag:20s}] ({time.time()-t1:4.0f}s) | QSM_all={qa:.5f} ({qa-q0_all:+.5f}) QSM_late={ql:.5f} ({ql-q0_late:+.5f}) | "
            f"NDCG={nd.mean():.6f} ({nd.mean()-nd0:+.6f}) | std v/t={vp.std():.4f}/{tp.std():.4f} ({100*tp.std()/max(vp.std(),1e-9):.1f}%)",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vp.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tp.astype(np.float32))

    # 1. GPU XGBoost rank:ndcg (LambdaMART listwise residual — BRAND NEW PARADIGM!)
    t1 = time.time()
    dtr_rk = xgb.QuantileDMatrix(X_tr, label=y_tr, qid=gid_tr, base_margin=init_tr)
    dv = xgb.DMatrix(X_v)
    dt = xgb.DMatrix(X_t)
    vp, tp = np.zeros(len(X_v)), np.zeros(len(X_t))
    p_ndcg = dict(objective="rank:ndcg", tree_method="hist", device=a.device, learning_rate=0.03,
                  max_depth=6, min_child_weight=100.0, subsample=0.8, colsample_bytree=0.50, reg_lambda=80.0, max_bin=256)
    for sd in (101, 102):
        bst = xgb.train({**p_ndcg, "seed": sd}, dtr_rk, num_boost_round=800)
        vp += bst.predict(dv, output_margin=True) / 2.0
        tp += bst.predict(dt, output_margin=True) / 2.0
    audit("R292v2_XGB_NDCG_d6", vp, tp, t1)
    del dtr_rk

    # 2. GPU XGBoost logistic residuals (d7, d8, LG63) over enriched 115-feature slate-competition matrix!
    dtr_lg = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=init_tr)
    for tag, params, n_it, seeds in [
        ("R292v2_XGB_BCE_d7", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.025,
                                   max_depth=7, min_child_weight=120.0, subsample=0.8, colsample_bytree=0.45, reg_lambda=90.0, max_bin=256), 1000, (201, 202)),
        ("R292v2_XGB_BCE_d8", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.020,
                                   max_depth=8, min_child_weight=200.0, subsample=0.8, colsample_bytree=0.40, reg_lambda=150.0, max_bin=256), 1000, (211, 212)),
        ("R292v2_XGB_LG63", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025,
                                 max_leaves=63, max_depth=10, min_child_weight=120.0, subsample=0.8, colsample_bytree=0.45, reg_lambda=90.0, max_bin=256), 1000, (221, 222)),
    ]:
        t1 = time.time()
        vp, tp = np.zeros(len(X_v)), np.zeros(len(X_t))
        for sd in seeds:
            bst = xgb.train({**params, "seed": sd}, dtr_lg, num_boost_round=n_it)
            vp += bst.predict(dv, output_margin=True) / len(seeds)
            tp += bst.predict(dt, output_margin=True) / len(seeds)
        audit(tag, vp, tp, t1)
    del dtr_lg, dv, dt

    # 3. GPU CatBoost QuerySoftMax d7 over enriched 115-feature slate-competition matrix (1 strong seed = ~9 min!)
    t1 = time.time()
    p_tr = Pool(X_tr, label=y_tr, group_id=gid_tr, baseline=init_tr)
    p_v0 = Pool(X_v, group_id=gid_v, baseline=np.zeros(len(X_v), np.float64))
    p_t0 = Pool(X_t, group_id=gid_t, baseline=np.zeros(len(X_t), np.float64))
    cb = CatBoostRanker(loss_function="QuerySoftMax", iterations=1100, learning_rate=0.04, depth=7,
                        l2_leaf_reg=60.0, border_count=128, task_type="GPU", random_seed=301, verbose=0)
    cb.fit(p_tr)
    audit("R292v2_CB_QSM_d7", cb.predict(p_v0), cb.predict(p_t0), t1)
    print(f"ALL R292 v2 SLATE-COMPETITION RANKERS COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
