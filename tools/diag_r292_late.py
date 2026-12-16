"""Deep 10-second diagnostic of R292 & TSG on fit/tune/late, fresh(st_ic==0) vs warm(st_ic>0), and scale alpha!"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")
R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
TSG = Path("runs/v042/pod_pull/topset_graft")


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
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    st_ic_v = np.load(NN / "val/st_ic.npy")
    fresh_v = st_ic_v == 0
    fit_v, tune_v, late_v = splits()
    r_fit, r_tune, r_late = [np.repeat(s, m_v) for s in (fit_v, tune_v, late_v)]

    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_global + 0.75 * (res_v.x[0] * sd_rv)
    s1_v = tau_fv * base_zv

    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    b1 = np.where(has_v, np.load("runs/mega-counter-v2/val_b1.npy") - np.load("runs/mega-counter-v2/val_b1.npy")[~has_v].mean(), 0.0)
    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    s37_c = s1_v + 0.95 * b1
    s37_e = s37_c + 1e3 * hits_v - 3.0 * neg_v
    nd0 = ndcg_by_group(y_v, s37_e, m_v, (None,))["ndcg"]
    q0 = [qsm_loss(s37_c, y_v, m_v, mk) for mk in (m_v > 0, fit_v, tune_v, late_v)]

    print(f"BASE v037: val={nd0.mean():.6f} (fit={nd0[fit_v].mean():.5f} tune={nd0[tune_v].mean():.5f} late={nd0[late_v].mean():.5f})")
    print("Fresh rate by split: fit=", f"{fresh_v[r_fit].mean():.3f}", "tune=", f"{fresh_v[r_tune].mean():.3f}", "late=", f"{fresh_v[r_late].mean():.3f}")
    print("\n--- Per-Model Breakdown (at alpha=0.80 over v037) + Fresh-vs-Warm mean shift ---")
    for k, p in [
        ("R292_CB_QSM_d6", R292 / "val_R292_CB_QSM_d6.npy"),
        ("R292_CB_QSM_d7", R292 / "val_R292_CB_QSM_d7.npy"),
        ("R292_XGB_BCE_d6", R292 / "val_R292_XGB_BCE_d6.npy"),
        ("R292_XGB_LG63", R292 / "val_R292_XGB_LG63.npy"),
        ("TSG1_L1_self", TSG / "TSG1_L1_self/val_delta.npy"),
        ("TSG2_M4_self", TSG / "TSG2_M4_self/val_delta.npy"),
        ("TSG3_L1_6L6M", TSG / "TSG3_L1_6L6M/val_delta.npy"),
        ("TSG4_M4_6L6M", TSG / "TSG4_M4_6L6M/val_delta.npy"),
    ]:
        r = np.load(p).astype(np.float64)
        nd = ndcg_by_group(y_v, s37_e + 0.80 * r, m_v, (None,))["ndcg"]
        qs = [qsm_loss(s37_c + 0.80 * r, y_v, m_v, mk) - q0[i] for i, mk in enumerate((m_v > 0, fit_v, tune_v, late_v))]
        # Compute mean delta on fresh vs warm, and also within-feed NDCG on feeds with clicks on fresh vs warm!
        dm_f = r[fresh_v].mean() - r[~fresh_v].mean()
        # Check residual calibration (slope & fresh intercept) in logistic regression!
        st = np.r_[0, np.cumsum(m_v)[:-1]]
        r_centered = r - np.repeat(np.add.reduceat(r, st) / m_v, m_v)
        print(
            f"  {k:16s} | dNDCG: all={nd.mean()-nd0.mean():+.5f} fit={nd[fit_v].mean()-nd0[fit_v].mean():+.5f} "
            f"tune={nd[tune_v].mean()-nd0[tune_v].mean():+.5f} late={nd[late_v].mean()-nd0[late_v].mean():+.5f} | "
            f"dQSM: fit={qs[1]:+.5f} tune={qs[2]:+.5f} late={qs[3]:+.5f} | fresh-warm={dm_f:+.4f}",
            flush=True,
        )

    # Check optimal fresh-vs-warm bias correction on R292_XGB_LG63 and TSG3!
    print("\n--- Check Fresh-vs-Warm Calibration (slope on r and intercept on fresh_v!) ---")
    for k, p in [
        ("R292_CB_QSM_d6", R292 / "val_R292_CB_QSM_d6.npy"),
        ("R292_XGB_LG63", R292 / "val_R292_XGB_LG63.npy"),
        ("TSG1_L1_self", TSG / "TSG1_L1_self/val_delta.npy"),
        ("TSG3_L1_6L6M", TSG / "TSG3_L1_6L6M/val_delta.npy"),
    ]:
        r = np.load(p).astype(np.float64)
        for sp_name, mask in [("fit+tune", fit_v | tune_v), ("late", late_v)]:
            rm = np.repeat(mask, m_v)
            # Fit [alpha*r + beta*fresh_v] via QSM loss!
            def obj(w):
                return qsm_loss(s37_c + w[0] * r + w[1] * fresh_v.astype(np.float64), y_v, m_v, mask)
            res = minimize(obj, [0.8, 0.0], method="Nelder-Mead")
            print(f"  {k:16s} [{sp_name:8s}] opt_alpha={res.x[0]:+.3f} opt_fresh_bias={res.x[1]:+.4f} (dQSM={res.fun - qsm_loss(s37_c, y_v, m_v, mask):+.5f})")


if __name__ == "__main__":
    main()
