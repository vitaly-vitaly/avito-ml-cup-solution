"""Ultra-Fast 2.5-Minute L40S GPU Nonlinear Stage-2 v4+LUPI Upgrade!
Adds our newly-discovered blocks['v4'] (21 user-category / user-click alignment cols that jumped Linear QSM
to 0.40345 / QSM_all 3.70615!) + any passing LUPI upgrades into base_v, and trains 4 diverse nonlinear
residual rankers (GPU_CB_QSM_v4_d5, GPU_CB_QSM_v4_d6, GPU_XGB_v4_d4, GPU_XGB_v4_LG23) in ~2.5 min!
"""

import argparse
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from tools.score_global_choices import paired, splits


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


def fcenter(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    return x - np.repeat(np.add.reduceat(x, st) / m, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/v042/nonlinear_qsm_v4_gpu"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    D = np.load(a.bundle)
    Xv, Xt = D["Xv"].astype(np.float32), D["Xt"].astype(np.float32)
    base_v = D["base_v"].astype(np.float64)
    base_v_eval = D["base_v_eval"].astype(np.float64)
    s37_v = D["s37_v"].astype(np.float64)
    y_v, m_v, m_t = D["y_v"], D["m_v"], D["m_t"]
    uid_v, fid_v = D["uid_v"], D["fid_v"]

    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    keys = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64))
    folds = feed_hash_fold(keys.astype(np.uint64), 5, seed=42)
    row_fold = np.repeat(folds, m_v)
    gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
    r_ft = np.repeat(fit_v | tune_v, m_v)
    r_la = np.repeat(late_v, m_v)
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]
    qa0 = qsm_loss(base_v, y_v, m_v, m_v > 0)
    ql0 = qsm_loss(base_v, y_v, m_v, late_v)
    print(f"Loaded v4 Nonlinear bundle: Xv={Xv.shape}, Xt={Xt.shape} | base QSM all={qa0:.5f} late={ql0:.5f}", flush=True)

    def audit(tag, oof_r, tst_r, fwd_la, t1, scale=1.0):
        ov_c = fcenter(oof_r, m_v)
        tv_c = fcenter(tst_r, m_t)
        ff = np.zeros_like(ov_c); ff[r_la] = fcenter(fwd_la, m_v[late_v])
        nd = ndcg_by_group(y_v, base_v_eval + scale * ov_c, m_v, (None,))["ndcg"]
        qa = qsm_loss(base_v + scale * ov_c, y_v, m_v, m_v > 0)
        ql = qsm_loss(base_v + scale * ov_c, y_v, m_v, late_v)
        qf = qsm_loss(base_v + scale * ff, y_v, m_v, late_v)
        qll = qsm_loss(base_v + scale * ov_c, y_v, m_v, llong_v)
        print(
            f"  [{tag:18s}] ({time.time()-t1:3.0f}s) | QSM: all={qa:.5f}({qa-qa0:+.5f}) late={ql:.5f}({ql-ql0:+.5f}) fwdL={qf:.5f}({qf-ql0:+.5f}) ll={qll:.5f} | "
            f"val={nd.mean():.6f} (vs37 {nd.mean()-nd37.mean():+.5f}) | c_std v/t={ov_c.std():.4f}/{tv_c.std():.4f} ({100*tv_c.std()/max(ov_c.std(),1e-9):.1f}%)",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", ov_c.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tv_c.astype(np.float32))
        np.save(a.out / f"fwdlate_{tag}.npy", fcenter(fwd_la, m_v[late_v]).astype(np.float32))

    # 1. GPU CatBoost QuerySoftMax d5 & d6 (1 strong seed each -> ~180s total!)
    p_t0 = Pool(Xt, group_id=gid_t, baseline=np.zeros(len(Xt), np.float64))
    p_la0 = Pool(Xv[r_la], group_id=gid_v[r_la], baseline=np.zeros(int(r_la.sum()), np.float64))
    p_ft = Pool(Xv[r_ft], label=y_v[r_ft], group_id=gid_v[r_ft], baseline=base_v[r_ft])
    for tag, depth, iters, lr, l2, sd in [
        ("CB_v4_QSM_d5", 5, 650, 0.025, 75.0, 801),
        ("CB_v4_QSM_d6", 6, 550, 0.022, 95.0, 802),
    ]:
        t1 = time.time()
        oof, tst = np.zeros(len(y_v)), np.zeros(len(Xt))
        for k in range(5):
            tr, te = row_fold != k, row_fold == k
            cb = CatBoostRanker(loss_function="QuerySoftMax", iterations=iters, learning_rate=lr, depth=depth,
                                l2_leaf_reg=l2, border_count=128, task_type="GPU", random_seed=sd * 10 + k, verbose=0)
            cb.fit(Pool(Xv[tr], label=y_v[tr], group_id=gid_v[tr], baseline=base_v[tr]))
            oof[te] = cb.predict(Pool(Xv[te], group_id=gid_v[te], baseline=np.zeros(int(te.sum()), np.float64)))
            tst += cb.predict(p_t0) / 5.0
        cbf = CatBoostRanker(loss_function="QuerySoftMax", iterations=iters, learning_rate=lr, depth=depth,
                             l2_leaf_reg=l2, border_count=128, task_type="GPU", random_seed=sd * 10 + 99, verbose=0)
        cbf.fit(p_ft)
        audit(tag, oof, tst, cbf.predict(p_la0), t1, scale=1.0)

    # 2. GPU XGBoost Logistic Residual d4 & LG23 (1 strong seed each -> ~95s total!)
    cal_b = minimize(lambda w: np.mean(np.logaddexp(0, w[0] * base_v + w[1]) - y_v * (w[0] * base_v + w[1])), [1.0, -3.5], method="BFGS").x
    init_x = cal_b[0] * base_v + cal_b[1]
    dt = xgb.DMatrix(Xt); dla = xgb.DMatrix(Xv[r_la])
    for tag, params, n_it, sd in [
        ("XGB_v4_BCE_d4", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.025,
                               max_depth=4, min_child_weight=160.0, subsample=0.8, colsample_bytree=0.35, reg_lambda=90.0, max_bin=256), 500, 811),
        ("XGB_v4_LG23", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025,
                             max_leaves=23, max_depth=8, min_child_weight=200.0, subsample=0.8, colsample_bytree=0.35, reg_lambda=120.0, max_bin=256), 450, 812),
    ]:
        t1 = time.time()
        oof, tst = np.zeros(len(y_v)), np.zeros(len(Xt))
        for k in range(5):
            tr, te = row_fold != k, row_fold == k
            bst = xgb.train({**params, "seed": sd * 10 + k}, xgb.QuantileDMatrix(Xv[tr], label=y_v[tr], base_margin=init_x[tr]), num_boost_round=n_it)
            oof[te] = bst.predict(xgb.DMatrix(Xv[te]), output_margin=True)
            tst += bst.predict(dt, output_margin=True) / 5.0
        bst_f = xgb.train({**params, "seed": sd * 10 + 99}, xgb.QuantileDMatrix(Xv[r_ft], label=y_v[r_ft], base_margin=init_x[r_ft]), num_boost_round=n_it)
        audit(tag, oof, tst, bst_f.predict(dla, output_margin=True), t1, scale=0.35)

    print(f"V4 NONLINEAR GPU UPGRADE COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
