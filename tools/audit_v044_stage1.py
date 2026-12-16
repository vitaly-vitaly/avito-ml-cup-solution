"""Audit MR2_MegaV2 + DIR1_DeepInt + FT533v2_6L6M standalone, pairwise corr, val/test parity, fresh vs warm,
AND immediate additive lift on top of confirmed v042a & v043 (ALL 5 splits + FWD->late + QSM)!
"""
from pathlib import Path
import numpy as np
from avito.metrics import ndcg_by_group
from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.make_sub3 import zscore

NN = Path("artifacts/nn")
D44 = Path("/data/avito_v044")


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    st_v = np.load(NN / "val/st_ic.npy"); fr_v = st_v == 0
    fit, tune, late = val_splits(); ll = late & (m_v > 150)

    L_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], 0)
    M_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], 0)
    L_t = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], 0)
    M_t = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], 0)
    orig_v = 0.55 * L_v + 0.45 * M_v
    orig_t = 0.55 * L_t + 0.45 * M_t

    ftL_v = np.mean([np.load(D44 / f"ft533_v2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], 0)
    ftM_v = np.mean([np.load(D44 / f"ft533_v2/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], 0)
    ftL_t = np.mean([np.load(D44 / f"ft533_v2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], 0)
    ftM_t = np.mean([np.load(D44 / f"ft533_v2/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], 0)
    ft_v = 0.55 * ftL_v + 0.45 * ftM_v
    ft_t = 0.55 * ftL_t + 0.45 * ftM_t

    mr2_v = np.load(D44 / "MR2_MegaV2/val_scores.npy").astype(np.float64)
    mr2_t = np.load(D44 / "MR2_MegaV2/test_scores.npy").astype(np.float64)
    dir1_v = np.load(D44 / "DIR1_DeepInt/val_scores.npy").astype(np.float64)
    dir1_t = np.load(D44 / "DIR1_DeepInt/test_scores.npy").astype(np.float64)
    dir1q_v = np.load(D44 / "DIR1_DeepInt/val_scores_qsm.npy").astype(np.float64)
    dir1q_t = np.load(D44 / "DIR1_DeepInt/test_scores_qsm.npy").astype(np.float64)
    dir1_b_v = 0.5 * dir1_v + 0.5 * dir1q_v
    dir1_b_t = 0.5 * dir1_t + 0.5 * dir1q_t

    def show(nm, sv, st=None):
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        qa, ql, qll = [qsm_loss_np(sv, y_v, m_v, mk) for mk in (m_v > 0, late, ll)]
        par = f"std v/t={sv.std():.3f}/{st.std():.3f}({100*st.std()/sv.std():.1f}%)" if st is not None else ""
        # Check warm-fresh gap
        gap = sv[~fr_v].mean() - sv[fr_v].mean()
        print(f"  {nm:30s} | all={nd.mean():.6f} fit={nd[fit].mean():.5f} tune={nd[tune].mean():.5f} late={nd[late].mean():.5f} ll={nd[ll].mean():.5f} | QSM a={qa:.5f} l={ql:.5f} ll={qll:.5f} | wf={gap:+.3f} {par}")

    print("=== [1] STANDALONE STAGE-1 MODELS (ZERO VAL LABELS!) ===")
    show("Orig 6L+6M (12 models)", orig_v, orig_t)
    show("FT533v2 6L+6M (12 models)", ft_v, ft_t)
    show("MR2_MegaV2 (1 model, G16!)", mr2_v, mr2_t)
    show("DIR1_DeepInt best (no G16!)", dir1_v, dir1_t)
    show("DIR1_DeepInt best_qsm", dir1q_v, dir1q_t)
    show("DIR1_DeepInt 50/50", dir1_b_v, dir1_b_t)

    print("\n=== [2] PAIRWISE WITHIN-FEED CORRELATIONS (VAL / TEST) ===")
    zv = {k: zscore(v, m_v) for k, v in [("orig", orig_v), ("ft533", ft_v), ("MR2", mr2_v), ("DIR1", dir1_b_v)]}
    zt = {k: zscore(v, m_t) for k, v in [("orig", orig_t), ("ft533", ft_t), ("MR2", mr2_t), ("DIR1", dir1_b_t)]}
    for a, b in [("orig", "MR2"), ("orig", "DIR1"), ("MR2", "DIR1"), ("ft533", "MR2"), ("ft533", "DIR1")]:
        cv = np.corrcoef(zv[a], zv[b])[0, 1]
        ct = np.corrcoef(zt[a], zt[b])[0, 1]
        print(f"  corr({a:5s}, {b:5s}): val={cv:.5f}  test={ct:.5f}")

    print("\n=== [3] MULTI-ARCHITECTURE STAGE-1 ENSEMBLES (RAW LOGIT SPACE, ZERO VAL LABELS!) ===")
    s_lm = 0.55 * orig_v + 0.45 * ft_v
    t_lm = 0.55 * orig_t + 0.45 * ft_t
    show("6L+6M + FT533v2 (base)", s_lm, t_lm)
    for w_mr, w_di in [(0.35, 0.00), (0.00, 0.25), (0.35, 0.20), (0.40, 0.20), (0.45, 0.20), (0.50, 0.25)]:
        w_lm = 1.0 - w_mr - w_di
        ev = w_lm * s_lm + w_mr * mr2_v + w_di * dir1_b_v
        et = w_lm * t_lm + w_mr * mr2_t + w_di * dir1_b_t
        show(f"LM={w_lm:.2f} MR2={w_mr:.2f} DIR1={w_di:.2f}", ev, et)


if __name__ == "__main__":
    main()
