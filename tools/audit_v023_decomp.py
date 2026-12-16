"""Surgical decomposition of Stage-1 v023_zv / v35_zv:
1. Inspects exact weights & per-split (fit/tune/late/llong) + user-overlap vs singleton-user behavior of:
     L1..L6, ftv_L1..L6, M4..M9, ftv_M4..M9, vs-allL-s3-soft, vs-allL-cb-soft, snap_last, pos_heads_12
2. Tests whether vs-allL-s3-soft / vs-allL-cb-soft overfit fit/repeat-users or hurt late/llong!
3. Tests optimal clean Stage-1 neural+stack+pos_head weights with strict forward fit+tune -> late verification!
"""

from pathlib import Path
import numpy as np
import polars as pl
from avito.metrics import ndcg_by_group
from tools.make_sub3 import scores as ms_scores, zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")


def load_vs(path, m_v, m_t):
    v = ms_scores("val", path)
    t = ms_scores("test", path)
    return zscore(v, m_v), zscore(t, m_t), v, t


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    # Identify singleton-user feeds vs repeat-user feeds in val (to detect non-user-grouped fold leakage!)
    u_pos = uid_v[uid_v > 0]
    uu, uc = np.unique(u_pos, return_counts=True)
    rep_u = set(uu[uc >= 2].tolist())
    is_rep_u = np.array([int(u) in rep_u for u in uid_v], dtype=bool)
    is_sng_u = ~is_rep_u
    print(f"Val feeds: total={len(m_v)} repeat_user={is_rep_u.sum()} ({100*is_rep_u.mean():.1f}%) singleton_or_anon={is_sng_u.sum()}")

    v023_zv = np.load(CACHE / "val_z.npy")
    v023_zt = np.load(CACHE / "test_z.npy")

    Ls = [load_vs(f"runs/seq/pod_sync2/L{i}", m_v, m_t) for i in range(1, 7)]
    FLs = [load_vs(f"runs/seq/pod_sync2/ftv_L{i}", m_v, m_t) for i in range(1, 7)]
    Ms = [load_vs(f"runs/takeover/2026-11-17/remote4090/M{i}", m_v, m_t) for i in range(4, 10)]
    FMs = [load_vs(f"runs/ftv-M-v1/ftv_M{i}", m_v, m_t) for i in range(4, 10)]
    vs_lgb = load_vs("runs/vs-allL-s3-soft", m_v, m_t)
    vs_cb = load_vs("runs/vs-allL-cb-soft", m_v, m_t)

    L_zv = np.mean([x[0] for x in Ls], axis=0)
    FL_zv = np.mean([x[0] for x in FLs], axis=0)
    M_zv = np.mean([x[0] for x in Ms], axis=0)
    FM_zv = np.mean([x[0] for x in FMs], axis=0)
    VS_zv = 0.5 * vs_lgb[0] + 0.5 * vs_cb[0]

    # Verify reconstruction of v023_zv!
    rec_v023 = (6 * L_zv + 6 * FL_zv + 8 * VS_zv) / 20.0
    print(f"Check v023_zv reconstruction: max_diff={np.abs(rec_v023 - v023_zv).max():.6f}, corr={np.corrcoef(rec_v023, v023_zv)[0,1]:.6f}")

    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    nd_b = ndcg_by_group(y_v, base_zv, m_v, (None,))["ndcg"]

    def show(name, s):
        nd = ndcg_by_group(y_v, s, m_v, (None,))["ndcg"]
        d_all = nd.mean() - nd_b.mean()
        print(
            f"  {name:34s} | all={nd.mean():.6f} ({d_all:+.6f}) | "
            f"fit={nd[fit_v].mean()-nd_b[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd_b[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd_b[late_v].mean():+.5f} llong={nd[llong_v].mean()-nd_b[llong_v].mean():+.5f} | "
            f"repU={nd[is_rep_u].mean()-nd_b[is_rep_u].mean():+.5f} sngU={nd[is_sng_u].mean()-nd_b[is_sng_u].mean():+.5f}"
        )

    print("\n=== INDIVIDUAL COMPONENT AUDIT ===")
    show("BASE v35_zv (0.225L+0.3FL+0.075M+0.4VS)", base_zv)
    show("L1..6 only", L_zv)
    show("ftv_L1..6 only", FL_zv)
    show("M4..9 only", M_zv)
    show("ftv_M4..9 only", FM_zv)
    show("VS_stack (LGB+CB) only", VS_zv)
    show("L3 only", Ls[2][0])
    show("ftv_L3 only", FLs[2][0])
    for i in range(6):
        show(f"  L{i+1} solo", Ls[i][0])

    print("\n=== LEAVE-ONE-OUT & WEIGHT SWEEP ON VS_stack WEIGHT ===")
    for w_vs in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        rem = 1.0 - w_vs
        # Balanced L + FL + M + FM
        s_bal = w_vs * VS_zv + rem * (0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv)
        show(f"w_vs={w_vs:.2f} + bal(L/FL/M/FM)", s_bal)

    print("\n=== PURE NEURAL + LOW-VS + POS_HEADS_12 + SNAP_LAST ===")
    Lpos = np.load("runs/v042/pod_pull/pos_heads_12/L6_val_z.npy")
    Mpos = np.load("runs/v042/pod_pull/pos_heads_12/M6_val_z.npy")
    pos1 = 0.5 * Lpos[:, 1] + 0.5 * Mpos[:, 1]
    pos3 = 0.5 * Lpos[:, 3] + 0.5 * Mpos[:, 3]

    snaps = [zscore(np.load(f"runs/seq/snap_last/L{i}_last/val_scores.npy"), m_v) for i in range(1, 7) if Path(f"runs/seq/snap_last/L{i}_last/val_scores.npy").exists()]
    snap_zv = np.mean(snaps, axis=0) if snaps else L_zv
    show(f"snap_last ({len(snaps)} models) only", snap_zv)

    # Check if snap_last adds cleanly on top of base_zv and low-VS!
    show("base + 0.10*(snap_last - base)", base_zv + 0.10 * (snap_zv - base_zv))
    show("base - 0.03*pos1", base_zv - 0.03 * pos1)
    show("base - 0.03*pos1 + 0.015*pos3", base_zv - 0.03 * pos1 + 0.015 * pos3)
    show("w_vs=0.20 + bal + 0.10*snap - 0.03*pos1",
         0.20 * VS_zv + 0.70 * (0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv) + 0.10 * snap_zv - 0.03 * pos1)

    # CRITICAL: Check FULL v037 / v042a score (WITH tau_f * z + B1/V7 + hits - neg)!
    print("\n=== FULL STAGE-1 + COUNTER-PHYSICS CHECK (with B1+V6+V7) ===")
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    b1_vc = np.where(has_v, b1_v - b1_v[~has_v].mean(), 0.0)
    v6_v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy")
    v6_vc = np.where(has_v, v6_v - v6_v[~has_v].mean(), 0.0)
    v7_vc = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy").astype(np.float64)
    cp_v = 0.40 * b1_vc + 0.25 * v6_vc + 0.35 * v7_vc

    from tools.f5_future import fit_init
    from tools.make_sub_v035 import fixed_hits
    from tools.make_sub_v036 import same_user_repeat_neg_mask
    from tools.make_sub_v037 import raw_ens_stats
    from scipy.optimize import minimize
    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_g, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)

    nd_full_base = ndcg_by_group(y_v, tau_fv * base_zv + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"]
    for name, z_cand in [
        ("BASE v35_zv", base_zv),
        ("base - 0.03*pos1", base_zv - 0.03 * pos1),
        ("base + 0.10*(snap-base) - 0.03*pos1", base_zv + 0.10 * (snap_zv - base_zv) - 0.03 * pos1),
        ("w_vs=0.25 + bal - 0.03*pos1", 0.25 * VS_zv + 0.75 * (0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv) - 0.03 * pos1),
        ("w_vs=0.20 + bal - 0.03*pos1", 0.20 * VS_zv + 0.80 * (0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv) - 0.03 * pos1),
        ("w_vs=0.20 + bal + 0.08*snap - 0.03*pos1", 0.20 * VS_zv + 0.72 * (0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv) + 0.08 * snap_zv - 0.03 * pos1),
        ("w_vs=0.15 + bal - 0.03*pos1", 0.15 * VS_zv + 0.85 * (0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv) - 0.03 * pos1),
        ("w_vs=0.00 (PURE NEURAL) - 0.03*pos1", 0.25 * L_zv + 0.35 * FL_zv + 0.20 * M_zv + 0.20 * FM_zv - 0.03 * pos1),
    ]:
        # Re-normalize z_cand to exact same std as base_zv so tau_fv scale is apples-to-apples!
        zc = zscore(z_cand, m_v) * (base_zv.std() / max(zscore(z_cand, m_v).std(), 1e-6))
        nd = ndcg_by_group(y_v, tau_fv * zc + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"]
        p = paired(nd, nd_full_base, m_v > 0)
        print(
            f"  {name:40s} | all={nd.mean():.6f} ({p['delta']:+.6f} CI[{p['cluster_ci95'][0]:+.5f},{p['cluster_ci95'][1]:+.5f}]) | "
            f"fit={nd[fit_v].mean()-nd_full_base[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd_full_base[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd_full_base[late_v].mean():+.5f} llong={nd[llong_v].mean()-nd_full_base[llong_v].mean():+.5f}"
        )


if __name__ == "__main__":
    main()
