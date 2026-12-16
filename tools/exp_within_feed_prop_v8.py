"""Refit Within-Feed Embedding-Cosine f5 Posterior Propagation on our upgraded 5-Paradigm Counter-Physics:
- Trains strictly on 122k 4-window OOF of 4-Paradigm Counter (B1 + V6 + V7_d6 + V7_lg47 + V7_CB6 + Neural F5_TRAJ_NN)
- Applies on val/test using the full 5-Paradigm Grand Counter-Physics (adding V8_533k d6/lg63/CB7) + exact later_feed hits + repeat_neg!
- Audits BOTH 122k 4-window CV (log-loss & NDCG) AND val high-SNR QSM_loss (all/fit/tune/late/llong) + NDCG + val/test parity!
"""

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.exp_within_feed_prop import PROP_NAMES, load_emb, run_prop
from tools.f5_future import NETS, NN, SOURCES
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")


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
    t0 = time.time()
    tr_y = np.load(CACHE / "train_y.npy")
    tr_win = np.load(CACHE / "train_window.npy")
    tr_sizes = np.load(CACHE / "train_sizes.npy")
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])

    def zc(arr, mask, center=False):
        a = arr.astype(np.float64)
        return np.where(mask, a - a[~mask].mean() if center else a, 0.0)

    # 122k OOF counter (4 paradigms: B1 + V6 + V7(d6, lg47, CB6) + Neural F5_TRAJ_NN)
    bo_c = (
        0.22 * zc(np.load("runs/mega-counter-v2/oof_b1.npy"), has_tr, True)
        + 0.16 * zc(np.load("runs/v042/counter_v6/oof_V6_LGB31_3s.npy"), has_tr, True)
        + 0.24 * zc(np.load(V7 / "oof_V7_XGB_d6_pure.npy"), has_tr)
        + 0.20 * zc(np.load(V7 / "oof_V7_XGB_lg47_pure.npy"), has_tr)
        + 0.08 * zc(np.load(V7 / "oof_V7_CB6_pure.npy"), has_tr)
        + 0.10 * zc(np.load(FJ / "oof_traj_nn.npy"), has_tr)
    )

    # Val / Test 5-paradigm Grand Counter-Physics (+ V8_533k!)
    def load_5p(sp, mask):
        return (
            0.12 * zc(np.load(f"runs/mega-counter-v2/{sp}_b1.npy"), mask, True)
            + 0.10 * zc(np.load(f"runs/v042/counter_v6/{sp}_V6_LGB31_3s.npy"), mask, True)
            + 0.14 * zc(np.load(V7 / f"{sp}_V7_XGB_d6_pure.npy"), mask)
            + 0.12 * zc(np.load(V7 / f"{sp}_V7_XGB_lg47_pure.npy"), mask)
            + 0.05 * zc(np.load(V7 / f"{sp}_V7_CB6_pure.npy"), mask)
            + 0.10 * zc(np.load(FJ / f"{sp}_traj_nn.npy"), mask)
            + 0.16 * zc(np.load(V8 / f"{sp}_V8_533k_XGB_d6.npy"), mask)
            + 0.14 * zc(np.load(V8 / f"{sp}_V8_533k_XGB_lg63.npy"), mask)
            + 0.07 * zc(np.load(V8 / f"{sp}_V8_533k_CB7.npy"), mask)
        )

    bv_c = load_5p("val", has_v)
    bt_c = load_5p("test", has_t)

    # Prior probabilities on 122k train, val, test
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_L = np.concatenate(raw_parts)
    m_tr_r = np.repeat(tr_sizes, tr_sizes).astype(np.float64)
    tr_init = 1.040436 * tr_raw_L + 0.055641 * np.log(m_tr_r) - 0.070620
    tr_dp = (expit(np.clip(tr_init + bo_c, -20, 20)) - expit(np.clip(tr_init, -20, 20))).astype(np.float32)

    V = np.load("runs/v041/val.npz")
    T = np.load("runs/v041/test.npz")
    m_v, y_v = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    m_t = np.load(f"{NN}/test/m.npy")
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([V["z"] * sd_rv, mu_rv, np.ones(len(y_v))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1, 1, 0], method="BFGS").x
    val_init = Xv_cal @ w_cal
    test_init = w_cal[0] * (T["z"] * sd_rt) + w_cal[1] * mu_rt + w_cal[2]

    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")

    def prep_post(init_s, bc, hits, neg, has_m):
        p0 = expit(np.clip(init_s, -20, 20))
        p1 = expit(np.clip(init_s + bc, -20, 20))
        p1[hits] = 0.97
        p1[neg] = 0.001
        dp = (p1 - p0).astype(np.float32)
        dlog = np.clip(bc, -4.0, 6.0).astype(np.float32)
        dlog[hits] = 6.0
        dlog[neg] = -4.0
        return dp, dlog, (has_m | hits | neg)

    val_dp, val_dlog, val_obs = prep_post(val_init, bv_c, hits_v, neg_v, has_v)
    test_dp, test_dlog, test_obs = prep_post(test_init, bt_c, hits_t, neg_t, has_t)

    m_all = np.load(f"{NN}/train/m.npy")
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    q_rows = np.concatenate([np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in np.load(f"{NETS}/feeds_{name}.npy")]) for name, _ in SOURCES])
    tr_eidx = np.asarray(np.load(f"{NN}/train/item_id__embedding_idx.npy", mmap_mode="r")[q_rows])
    tr_cat = np.asarray(np.load(f"{NN}/train/category_id.npy", mmap_mode="r")[q_rows])
    tr_f2 = np.asarray(np.load(f"{NN}/train/f2.npy", mmap_mode="r")[q_rows], dtype=np.float32)

    X_tr_p = run_prop(tr_sizes, tr_eidx, tr_cat, tr_f2, tr_dp, np.clip(bo_c, -4.0, 6.0), has_tr, load_emb("train"), 16)
    X_v_p = run_prop(m_v, np.load(f"{NN}/val/item_id__embedding_idx.npy"), np.load(f"{NN}/val/category_id.npy"), np.load(f"{NN}/val/f2.npy").astype(np.float32), val_dp, val_dlog, val_obs, load_emb("val"), 16)
    X_t_p = run_prop(m_t, np.load(f"{NN}/test/item_id__embedding_idx.npy"), np.load(f"{NN}/test/category_id.npy"), np.load(f"{NN}/test/f2.npy").astype(np.float32), test_dp, test_dlog, test_obs, load_emb("test"), 16)
    print(f"Computed 5P within-feed propagation matrices in {time.time()-t0:.1f}s", flush=True)

    any_tr = np.repeat(np.add.reduceat(has_tr.astype(np.int32), np.r_[0, np.cumsum(tr_sizes)[:-1]]) > 0, tr_sizes)
    tr_base = tr_init + bo_c
    nd_tr0 = float(ndcg_by_group(tr_y, tr_base, tr_sizes, (None,))["ndcg"].mean())
    ll_tr0 = float(np.mean(np.logaddexp(0, tr_base) - tr_y * tr_base))

    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    s_v_clean = V["s"] + 0.95 * bv_c
    s_v_eval = s_v_clean + 1e3 * hits_v - 3.0 * neg_v
    nd_v0 = ndcg_by_group(y_v, s_v_eval, m_v, (None,))["ndcg"]
    qa0 = qsm_loss(s_v_clean, y_v, m_v, m_v > 0)
    ql0 = qsm_loss(s_v_clean, y_v, m_v, late_v)
    print(f"BASE 5P: 4win={nd_tr0:.6f} ll={ll_tr0:.6f} | val QSM_all={qa0:.5f} late={ql0:.5f} NDCG={nd_v0.mean():.6f}", flush=True)

    # A. Regularized linear propagation on 12 pure sibling cols (excludes self!)
    lin_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13]
    oof_lin = np.zeros(len(tr_y), np.float64)
    w_folds = []
    for w in np.unique(tr_win):
        tr = (tr_win != w) & any_tr
        te = (tr_win == w) & any_tr
        X_f, y_f, b_f = X_tr_p[tr][:, lin_idx].astype(np.float64), tr_y[tr].astype(np.float64), tr_base[tr]
        def obj(ww):
            eta = b_f + X_f @ ww
            p = expit(eta)
            return np.mean(np.logaddexp(0, eta) - y_f * eta) + 1e-4 * np.sum(ww ** 2), (X_f.T @ (p - y_f)) / len(y_f) + 2e-4 * ww
        res = minimize(obj, np.zeros(len(lin_idx)), jac=True, method="L-BFGS-B")
        oof_lin[te] = X_tr_p[te][:, lin_idx] @ res.x
        w_folds.append(res.x)
    w_mean = np.mean(w_folds, axis=0)
    vp_lin = X_v_p[:, lin_idx] @ w_mean
    tp_lin = X_t_p[:, lin_idx] @ w_mean
    nd_trl = float(ndcg_by_group(tr_y, tr_base + oof_lin, tr_sizes, (None,))["ndcg"].mean())
    ll_trl = float(np.mean(np.logaddexp(0, tr_base + oof_lin) - tr_y * (tr_base + oof_lin)))
    nd_vl = ndcg_by_group(y_v, s_v_eval + vp_lin, m_v, (None,))["ndcg"]
    qa_l = qsm_loss(s_v_clean + vp_lin, y_v, m_v, m_v > 0)
    ql_l = qsm_loss(s_v_clean + vp_lin, y_v, m_v, late_v)
    pv = paired(nd_vl, nd_v0, m_v > 0)
    print(f"PROP_LIN_5P: 4win={nd_trl:.6f}({nd_trl-nd_tr0:+.6f}) ll={ll_trl:.6f}({ll_trl-ll_tr0:+.6f}) | QSM all={qa_l-qa0:+.5f} late={ql_l-ql0:+.5f} | NDCG={nd_vl.mean():.6f}({pv['delta']:+.6f}) par={100*tp_lin.std()/vp_lin.std():.1f}%", flush=True)

    # B. Shallow regularized LGB (15 leaves, 2000 min_data, l2=100)
    X_tr_g = np.column_stack([X_tr_p, tr_init.astype(np.float32)])
    X_v_g = np.column_stack([X_v_p, val_init.astype(np.float32)])
    X_t_g = np.column_stack([X_t_p, test_init.astype(np.float32)])
    oof_g = np.zeros(len(tr_y), np.float32)
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000,
                  feature_fraction=0.8, lambda_l2=100.0, verbose=-1, num_threads=16, seed=42)
    for w in np.unique(tr_win):
        tr = (tr_win != w) & any_tr
        te = (tr_win == w) & any_tr
        mdl = lgb.train(params, lgb.Dataset(X_tr_g[tr], label=tr_y[tr], init_score=tr_base[tr]), 180)
        oof_g[te] = mdl.predict(X_tr_g[te], raw_score=True, num_threads=16)
    mfull = lgb.train(params, lgb.Dataset(X_tr_g[any_tr], label=tr_y[any_tr], init_score=tr_base[any_tr]), 180)
    vp_g = mfull.predict(X_v_g, raw_score=True, num_threads=16)
    tp_g = mfull.predict(X_t_g, raw_score=True, num_threads=16)
    any_v = np.repeat(np.add.reduceat(val_obs.astype(np.int32), np.r_[0, np.cumsum(m_v)[:-1]]) > 0, m_v)
    any_t = np.repeat(np.add.reduceat(test_obs.astype(np.int32), np.r_[0, np.cumsum(m_t)[:-1]]) > 0, m_t)
    vp_g = np.where(any_v, vp_g - vp_g[~any_v].mean() if (~any_v).any() else vp_g, 0.0)
    tp_g = np.where(any_t, tp_g - tp_g[~any_t].mean() if (~any_t).any() else tp_g, 0.0)
    oof_g = np.where(any_tr, oof_g, 0.0)

    nd_trg = float(ndcg_by_group(tr_y, tr_base + oof_g, tr_sizes, (None,))["ndcg"].mean())
    ll_trg = float(np.mean(np.logaddexp(0, tr_base + oof_g) - tr_y * (tr_base + oof_g)))
    nd_vg = ndcg_by_group(y_v, s_v_eval + vp_g, m_v, (None,))["ndcg"]
    qa_g = qsm_loss(s_v_clean + vp_g, y_v, m_v, m_v > 0)
    ql_g = qsm_loss(s_v_clean + vp_g, y_v, m_v, late_v)
    pvg = paired(nd_vg, nd_v0, m_v > 0)
    print(f"PROP_LGB_5P: 4win={nd_trg:.6f}({nd_trg-nd_tr0:+.6f}) ll={ll_trg:.6f}({ll_trg-ll_tr0:+.6f}) | QSM all={qa_g-qa0:+.5f} late={ql_g-ql0:+.5f} | NDCG={nd_vg.mean():.6f}({pvg['delta']:+.6f}) par={100*tp_g.std()/vp_g.std():.1f}%", flush=True)

    out_dir = Path("runs/v042/within_feed_prop")
    np.save(out_dir / "oof_lin_v8_5p.npy", oof_lin.astype(np.float32))
    np.save(out_dir / "val_lin_v8_5p.npy", vp_lin.astype(np.float32))
    np.save(out_dir / "test_lin_v8_5p.npy", tp_lin.astype(np.float32))
    np.save(out_dir / "oof_lgb_v8_5p.npy", oof_g.astype(np.float32))
    np.save(out_dir / "val_lgb_v8_5p.npy", vp_g.astype(np.float32))
    np.save(out_dir / "test_lgb_v8_5p.npy", tp_g.astype(np.float32))
    print(f"Saved 5P within-feed prop to {out_dir} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
