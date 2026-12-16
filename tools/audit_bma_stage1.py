"""Test Bayes-Optimal Probability Averaging (BMA: sum_k w_k P_k) vs Logit/Z-Score Averaging (Geometric Mean)
AND optimal Stage-1 mixing across L1..6, M4..9, ftv_L1..6, ftv_M4..9, VS_lgb, VS_cb, pos_heads_12, gU..P6!
Strict evaluation on ALL 4 val splits (fit/tune/late/llong) + strict FWD->late!
"""

from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from avito.metrics import ndcg_by_group
from tools.make_sub3 import blend as ms_blend, scores as ms_scores, zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
C = Path("artifacts/future_counter/v1")


def feed_softmax(s, m, temp=1.0):
    st = np.r_[0, np.cumsum(m)[:-1]]
    x = s.astype(np.float64) / temp
    mx = np.repeat(np.maximum.reduceat(x, st), m)
    ex = np.exp(x - mx)
    return ex / np.repeat(np.add.reduceat(ex, st), m)


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    # Current v037 Stage-1 baseline
    v023_zv = np.load(C / "val_z.npy").astype(np.float64)
    L_raw = [np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)]
    M_raw = [np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)]
    ftL_raw = [np.load(f"runs/seq/pod_sync2/ftv_L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)]
    ftM_raw = [np.load(f"runs/ftv-M-v1/ftv_M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)]

    L_z = np.mean([zscore(x, m_v) for x in L_raw], axis=0)
    M_z = np.mean([zscore(x, m_v) for x in M_raw], axis=0)
    ftL_z = np.mean([zscore(x, m_v) for x in ftL_raw], axis=0)
    ftM_z = np.mean([zscore(x, m_v) for x in ftM_raw], axis=0)
    vs_lgb = zscore(ms_scores("val", "runs/vs-allL-s3-soft"), m_v)
    vs_cb = zscore(ms_scores("val", "runs/vs-allL-cb-soft"), m_v)

    bz37 = v023_zv + 0.075 * (M_z - L_z)
    nd37 = ndcg_by_group(y_v, bz37, m_v, (None,))["ndcg"]

    def show(tag, sc):
        nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
        p = paired(nd, nd37, m_v > 0)
        print(
            f"  {tag:36s} | val={nd.mean():.6f} ({p['delta']:+.6f} CI[{p['cluster_ci95'][0]:+.5f},{p['cluster_ci95'][1]:+.5f}]) | "
            f"fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd37[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd37[llong_v].mean():+.5f}"
        )

    print("=== 1. RAW LOGIT vs ZSCORE vs BAYESIAN PROBABILITY AVERAGING (BMA) ON 12 NEURAL MODELS (6L + 6M) ===")
    all12 = L_raw + M_raw
    nd_z12 = ndcg_by_group(y_v, 0.5 * L_z + 0.5 * M_z, m_v, (None,))["ndcg"]
    def show12(tag, sc):
        nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
        p = paired(nd, nd_z12, m_v > 0)
        print(
            f"  {tag:36s} | val={nd.mean():.6f} (vs Z12 {p['delta']:+.6f}) | "
            f"fit={nd[fit_v].mean()-nd_z12[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd_z12[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd_z12[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd_z12[llong_v].mean():+.5f}"
        )

    show12("12-model Z-score avg (geom mean)", 0.5 * L_z + 0.5 * M_z)
    show12("12-model RAW logit avg", np.mean(all12, axis=0))
    show12("12-model Sigmoid Prob avg (BMA)", np.mean([expit(x) for x in all12], axis=0))
    for temp in (0.7, 0.85, 1.0, 1.2):
        show12(f"12-model Softmax BMA (T={temp:.2f})", np.mean([feed_softmax(x, m_v, temp) for x in all12], axis=0))

    print("\n=== 2. FULL STAGE-1 FAMILY BMA vs LOGIT/ZSCORE (L, M, ftL, ftM, VS_lgb, VS_cb, pos_heads) ===")
    show("REF v037 Stage-1 (bz37)", bz37)
    # Check pure linear combinations with more M and ftM!
    for wm, wfm in [(0.15, 0.0), (0.20, 0.0), (0.10, 0.10), (0.15, 0.15), (0.20, 0.20)]:
        sc = (1.0 - wm - wfm) * bz37 + wm * M_z + wfm * ftM_z
        show(f"bz37 + {wm:.2f}*M + {wfm:.2f}*ftM (z)", sc)

    # BMA across the 5 distinct families (L, M, ftL, ftM, VS)!
    fams_z = [L_z, M_z, ftL_z, ftM_z, 0.45 * vs_lgb + 0.55 * vs_cb]
    # Calibrate each family to exact sigmoid probability on fit_v ONLY (zero leakage to tune/late!)
    r_fit = np.repeat(fit_v, m_v)
    fams_p = []
    for fz in fams_z:
        Xf = np.column_stack([fz, np.ones(len(fz))])
        w = minimize(lambda a: np.mean(np.logaddexp(0, Xf[r_fit] @ a) - y_v[r_fit] * (Xf[r_fit] @ a)), [1.0, -4.5], method="BFGS").x
        fams_p.append(expit(Xf @ w))
    w5 = [0.12, 0.22, 0.18, 0.18, 0.30]
    show("5-Family Z-avg (.12L .22M .18fL .18fM .30VS)", sum(wi * fi for wi, fi in zip(w5, fams_z)))
    show("5-Family BMA Prob avg (sigmoid)", sum(wi * pi for wi, pi in zip(w5, fams_p)))
    for temp in (0.75, 0.90, 1.05):
        show(f"5-Family Softmax BMA (T={temp:.2f})", sum(wi * feed_softmax(fi, m_v, temp) for wi, fi in zip(w5, fams_z)))

    # Check if blending BMA probability with linear z-score (e.g. 50% log(BMA) + 50% linear) beats BOTH!
    p_bma = sum(wi * feed_softmax(fi, m_v, 0.85) for wi, fi in zip(w5, fams_z))
    log_bma = zscore(np.log(np.maximum(p_bma, 1e-12)), m_v)
    lin_5 = zscore(sum(wi * fi for wi, fi in zip(w5, fams_z)), m_v)
    show("50% bz37 + 50% log(5-Fam Softmax BMA)", 0.5 * zscore(bz37, m_v) + 0.5 * log_bma)
    show("50% lin_5 + 50% log(5-Fam Softmax BMA)", 0.5 * lin_5 + 0.5 * log_bma)

    # Also check ALL extra models in runs/seq/pod_sync2/ (gU, gV, gX3, gY3, P5, P6, P2m, etc.)!
    print("\n=== 3. CHECK EXTRA STAGE-1 NEURAL MODELS IN runs/seq/ ===")
    extras = [
        "runs/seq/pod_sync2/gX3", "runs/seq/pod_sync2/gY3", "runs/seq/pod_sync2/P5",
        "runs/seq/pod_sync2/P6", "runs/seq/pod_sync2/P2m", "runs/seq/gU", "runs/seq/gV",
        "runs/seq/gW", "runs/seq/gT", "runs/seq/gS",
    ]
    ex_z = []
    for p in extras:
        f = Path(p) / "val_scores.npy"
        if f.exists():
            sc = np.load(f).astype(np.float64)
            nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"].mean()
            ex_z.append(zscore(sc, m_v))
            print(f"  {Path(p).name:10s}: solo val={nd:.6f}")
    if ex_z:
        ex_avg = np.mean(ex_z, axis=0)
        for alpha in (0.05, 0.10, 0.15):
            show(f"bz37 + {alpha:.2f}*extra10_z", (1 - alpha) * zscore(bz37, m_v) + alpha * ex_avg)


if __name__ == "__main__":
    main()
