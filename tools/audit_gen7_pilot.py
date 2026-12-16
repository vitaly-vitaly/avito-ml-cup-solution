"""Fast multi-slice head-to-head evaluator for Gen-7 NextItemCrossSetRanker pilots & flagships."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(x.astype(np.float64), st) / m, m)
    return (x - mu).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--prior-val", type=Path, default=Path("/workspace/avito/priors/prior_s1_val.npy"))
    ap.add_argument("--dirs", nargs="+", required=True, help="List of run directories containing val_scores*.npy")
    a = ap.parse_args()

    m = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    y = np.load(a.nn_dir / "val/target.npy").astype(np.float32)
    fr = np.load(a.nn_dir / "val/st_ic.npy") == 0
    ts = np.load(a.nn_dir / "val/timestamp.npy").astype(np.int64)
    day = (ts + 10800) // 86400
    d22, d24 = day == day.min(), day == day.max()
    _, _, late = val_splits(str(a.nn_dir))
    off = np.r_[0, np.cumsum(m.astype(np.int64))]
    c40 = np.array([fr[off[i] : off[i + 1]].mean() for i in range(len(m))]) >= 0.40
    m100 = m > 100
    all_v = m > 0

    prior = fc(np.load(a.prior_val).astype(np.float64), m) if a.prior_val.exists() else None
    p_sd = float(prior.std()) if prior is not None else 1.0
    if prior is not None:
        nd_p = ndcg_by_group(y, prior, m, (None,))["ndcg"]
        q_p = qsm_loss_np(prior, y, m, all_v)
        print(f"[PRIOR_S1_V049] ALL={nd_p.mean():.5f} d22={nd_p[d22].mean():.5f} d24={nd_p[d24].mean():.5f} M>100={nd_p[m100].mean():.5f} c40={nd_p[c40].mean():.5f} Q={q_p:.5f}")

    hdr = f"{'run':26s} | {'ALL':>7s} {'late':>7s} {'d22':>7s} {'d24':>7s} {'M>100':>7s} {'c40':>7s} | {'QSM':>7s} {'Ql':>7s} | {'corrP':>6s} {'+25%dALL':>8s} {'+25%dQ':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for d_s in a.dirs:
        d = Path(d_s)
        for nm in ("val_scores_qsm.npy", "val_scores.npy", "val_scores_best.npy"):
            p = d / nm
            if not p.exists():
                continue
            sc = fc(np.load(p).astype(np.float64), m)
            nd = ndcg_by_group(y, sc, m, (None,))["ndcg"]
            qa = qsm_loss_np(sc, y, m, all_v)
            ql = qsm_loss_np(sc, y, m, late)
            if prior is not None:
                corr = float(np.corrcoef(sc, prior)[0, 1])
                mix = 0.75 * prior + 0.25 * (sc * (p_sd / max(float(sc.std()), 1e-6)))
                nd_m = ndcg_by_group(y, mix, m, (None,))["ndcg"]
                q_m = qsm_loss_np(mix, y, m, all_v)
                d_all, d_q = float(nd_m.mean() - nd_p.mean()), float(q_m - q_p)
            else:
                corr, d_all, d_q = 0.0, 0.0, 0.0
            tag = f"{d.name}/{nm.replace('val_scores','').strip('_.') or 'last'}"
            print(
                f"{tag:26s} | {nd.mean():.5f} {nd[late].mean():.5f} {nd[d22].mean():.5f} {nd[d24].mean():.5f} "
                f"{nd[m100].mean():.5f} {nd[c40].mean():.5f} | {qa:.5f} {ql:.5f} | {corr:+.4f} {d_all:+.5f} {d_q:+.5f}"
            )


if __name__ == "__main__":
    main()
