"""Audit ALL unused local models (ftv_M4..M9, D0..D2, F1..F4, P*, Q*, g*, pos_heads_12, etc.)
strictly against v037 Stage-1 (v35_zv) and full v042a on ALL splits (fit/tune/late/llong) + val/test parity!
"""

from pathlib import Path
import numpy as np
from avito.metrics import ndcg_by_group
from tools.make_sub3 import blend as ms_blend, zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    v023_zv = np.load(CACHE / "val_z.npy")
    v023_zt = np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt = v023_zt + 0.075 * (M_zt - L_zt)

    nd_base = ndcg_by_group(y_v, base_zv, m_v, (None,))["ndcg"]
    print(f"BASE Stage-1 (v35_zv): all={nd_base.mean():.6f} fit={nd_base[fit_v].mean():.6f} tune={nd_base[tune_v].mean():.6f} late={nd_base[late_v].mean():.6f} llong={nd_base[llong_v].mean():.6f}\n")

    # Discover all dirs under runs/ containing BOTH val_scores.npy and test_scores.npy
    candidates = {}
    groups = {
        "ftv_M4_9": [f"runs/ftv-M-v1/ftv_M{i}" for i in range(4, 10)],
        "ftv_L1_6": [f"runs/seq/pod_sync2/ftv_L{i}" for i in range(1, 7)],
        "L1_6": [f"runs/seq/pod_sync2/L{i}" for i in range(1, 7)],
        "M4_9": [f"runs/takeover/2026-11-17/remote4090/M{i}" for i in range(4, 10)],
        "D0_2": [f"runs/dual-head/gpu/D{i}" for i in range(3)],
        "F1_4": [f"runs/seq/pod_sync2/F{i}" for i in range(1, 5)],
        "P_all": ["runs/seq/pod_sync2/P2m", "runs/seq/pod_sync2/P5", "runs/seq/pod_sync2/P6"],
        "ftv_P_all": ["runs/seq/pod_sync2/ftv_P2m", "runs/seq/pod_sync2/ftv_P5", "runs/seq/pod_sync2/ftv_P6_a"],
        "Q1_4": ["runs/seq/pod_sync2/Q1", "runs/seq/pod_sync2/Q2", "runs/seq/pod_sync2/Q3m", "runs/seq/pod_sync2/Q4m"],
        "ftv_g_all": ["runs/seq/pod_sync2/ftv_gU", "runs/seq/pod_sync2/ftv_gV", "runs/seq/pod_sync2/ftv_gX3", "runs/seq/pod_sync2/ftv_gY3"],
    }

    print("=== GROUP BLEND AUDIT (STRICTLY ON STAGE-1 BASE v35_zv) ===")
    loaded_groups = {}
    for gname, paths in groups.items():
        ok_p = [p for p in paths if (Path(p) / "val_scores.npy").exists() and (Path(p) / "test_scores.npy").exists()]
        if not ok_p:
            continue
        zv = np.mean([zscore(np.load(f"{p}/val_scores.npy"), m_v) for p in ok_p], axis=0)
        zt = np.mean([zscore(np.load(f"{p}/test_scores.npy"), m_t) for p in ok_p], axis=0)
        rv = np.mean([np.load(f"{p}/val_scores.npy") for p in ok_p], axis=0)
        rt = np.mean([np.load(f"{p}/test_scores.npy") for p in ok_p], axis=0)
        loaded_groups[gname] = (zv, zt, rv, rt)
        nd_g = ndcg_by_group(y_v, zv, m_v, (None,))["ndcg"]
        corr = float(np.corrcoef(zv, base_zv)[0, 1])
        # Test w=0.05, 0.10, 0.15, 0.25
        best_w, best_d, best_s = 0.0, -1.0, None
        for w in (0.04, 0.08, 0.12, 0.18, 0.25, 0.35):
            sc = base_zv + w * (zv - base_zv)
            nd_b = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            d_all = float(nd_b.mean() - nd_base.mean())
            if d_all > best_d:
                best_d = d_all
                best_w = w
                best_s = (
                    float(nd_b[fit_v].mean() - nd_base[fit_v].mean()),
                    float(nd_b[tune_v].mean() - nd_base[tune_v].mean()),
                    float(nd_b[late_v].mean() - nd_base[late_v].mean()),
                    float(nd_b[llong_v].mean() - nd_base[llong_v].mean()),
                )
        print(
            f"  {gname:10s} ({len(ok_p)}) | solo={nd_g.mean():.6f} (late={nd_g[late_v].mean():.6f}) corr={corr:.4f} | "
            f"raw_std v/t={rv.std():.3f}/{rt.std():.3f} | "
            f"blend w={best_w:.2f}: all={best_d:+.6f} fit={best_s[0]:+.5f} tune={best_s[1]:+.5f} late={best_s[2]:+.5f} llong={best_s[3]:+.5f}"
        )

    # Also check EVERY individual ftv_M4..M9 + D0..D2 + any other top runs under runs/!
    print("\n=== INDIVIDUAL MODEL CHECK: ftv_M4..M9 & other high-scoring runs ===")
    for p in sorted(Path("runs").rglob("val_scores.npy")):
        d = p.parent
        if not (d / "test_scores.npy").exists():
            continue
        if "submissions" in str(d) or "v042" in str(d) or "v041" in str(d):
            continue
        v = np.load(p)
        t = np.load(d / "test_scores.npy")
        if len(v) != len(y_v) or len(t) != int(m_t.sum()):
            continue
        vz = zscore(v, m_v)
        nd = ndcg_by_group(y_v, vz, m_v, (None,))["ndcg"]
        if nd.mean() >= 0.3940 or "ftv_M" in str(d) or "dual-head" in str(d) or "vs-allL" in str(d):
            corr = float(np.corrcoef(vz, base_zv)[0, 1])
            sc10 = base_zv + 0.10 * (vz - base_zv)
            nd10 = ndcg_by_group(y_v, sc10, m_v, (None,))["ndcg"]
            print(
                f"  {str(d):46s} | solo={nd.mean():.6f} (late={nd[late_v].mean():.6f}) corr={corr:.4f} | "
                f"@10%: all={nd10.mean()-nd_base.mean():+.6f} fit={nd10[fit_v].mean()-nd_base[fit_v].mean():+.5f} "
                f"tune={nd10[tune_v].mean()-nd_base[tune_v].mean():+.5f} late={nd10[late_v].mean()-nd_base[late_v].mean():+.5f} "
                f"llong={nd10[llong_v].mean()-nd_base[llong_v].mean():+.5f}"
            )

    # Check pos_heads_12 (L6 + M6) combined with ftv_M4..M9!
    ph_dir = Path("runs/v042/pod_pull/pos_heads_12")
    if (ph_dir / "L6_val_z.npy").exists() and (ph_dir / "M6_val_z.npy").exists():
        print("\n=== POS_HEADS_12 + ftv_M4..M9 COMBINATION CHECK ON STAGE-1 ===")
        Lpos = np.load(ph_dir / "L6_val_z.npy")
        Mpos = np.load(ph_dir / "M6_val_z.npy")
        # Check which column is pos_last3!
        for c in range(Lpos.shape[1]):
            pz = 0.5 * Lpos[:, c] + 0.5 * Mpos[:, c]
            for sgn in (-1.0, 1.0):
                nd_p = ndcg_by_group(y_v, base_zv + sgn * 0.03 * pz, m_v, (None,))["ndcg"]
                d_all = nd_p.mean() - nd_base.mean()
                if d_all > 0.00003:
                    print(
                        f"  pos_col[{c}] ({sgn:+.0f}*0.03): all={d_all:+.6f} fit={nd_p[fit_v].mean()-nd_base[fit_v].mean():+.5f} "
                        f"tune={nd_p[tune_v].mean()-nd_base[tune_v].mean():+.5f} late={nd_p[late_v].mean()-nd_base[late_v].mean():+.5f} "
                        f"llong={nd_p[llong_v].mean()-nd_base[llong_v].mean():+.5f}"
                    )


if __name__ == "__main__":
    main()
