"""Dump v037 score components (val + test) to runs/v041/ for fast iteration."""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
MC = Path("runs/mega-counter-v2")
OUT = Path("runs/v041")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    v023_zv = np.load(CACHE / "val_z.npy")
    v023_zt = np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt = v023_zt + 0.075 * (M_zt - L_zt)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    a_raw = res_v.x[0]
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    gam = 0.75
    tau_fv = (1.0 - gam) * tau_global + gam * (a_raw * sd_rv)
    tau_ft = (1.0 - gam) * tau_global + gam * (a_raw * sd_rt)
    b1_v = np.load(MC / "val_b1.npy")
    b1_t = np.load(MC / "test_b1.npy")
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy")[:, 0])
    b1_vc = np.where(has_v, b1_v, b1_v[~has_v].mean())
    b1_tc = np.where(has_t, b1_t, b1_t[~has_t].mean())
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    val_uid_r = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    test_uid_r = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t = neg_t.copy()
    neg_t[vt_rep["row"].to_numpy()] = True
    p_val_prior = expit(np.clip(Xv_cal @ res_v.x, -20.0, 20.0))
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.25) / (tj["exp_pos"].to_numpy() + 0.25)), 0.0)

    np.savez(OUT / "val.npz", s=tau_fv * base_zv, z=base_zv, tau=tau_fv, b1=b1_vc, has=has_v, hits=hits_v, neg=neg_v,
             y=y_v, m=m_v, fit=fit_v, tune=tune_v, late=late_v)
    np.savez(OUT / "test.npz", s=tau_ft * base_zt, z=base_zt, tau=tau_ft, b1=b1_tc, has=has_t, hits=hits_t, neg=neg_t,
             eb=eb_test, m=m_t)
    score = tau_fv * base_zv + 0.95 * b1_vc + 1e3 * hits_v - 3.0 * neg_v
    nd = ndcg_by_group(y_v, score, m_v, (None,))["ndcg"]
    print("v037 val all", nd.mean(), "tune", nd[tune_v].mean(), "late", nd[late_v].mean())


if __name__ == "__main__":
    main()
