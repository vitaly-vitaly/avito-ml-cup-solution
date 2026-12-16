"""Extract exact matched 533k / val / test Stage-1 prior from cached teacher_members for Counter-Physics v9 & F5Traj v9."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(x.astype(np.float64), st) / m, m)
    return (x.astype(np.float64) - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/avito/runs/v045/prior_v9_muon"))
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/teacher_members"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    m_tr = np.load(a.nn_dir / "train/m.npy")
    m_v = np.load(a.nn_dir / "val/m.npy")
    y_v = np.load(a.nn_dir / "val/target.npy")
    m_t = np.load(a.nn_dir / "test/m.npy")

    feeds = np.load(a.feeds_533k)
    co = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in feeds])
    m_f = m_tr[feeds]

    # Exact matched 5-model MuonTabR + Next-Gen prior across train_533k, val, and test!
    members = [
        ("MT1",  Path("runs/v045/MT1_full_luo_s951"), 0.42),
        ("MT2",  Path("runs/v045/MT2_poplight_s952"), 0.26),
        ("MR2",  Path("runs/v044/MR2_MegaV2"),        0.14),
        ("DIR2", Path("runs/v044/DIR2_DeepInt_G16"),  0.10),
        ("HC1",  Path("runs/v044/HC1_HierCat_G16"),   0.08),
    ]
    tr_acc = np.zeros(len(rows), dtype=np.float64)
    v_acc = np.zeros(len(y_v), dtype=np.float64)
    t_acc = np.zeros(int(m_t.sum()), dtype=np.float64)
    w_sum = 0.0
    for name, rdir, w in members:
        tr_p = a.cache_dir / f"{name}_fp16.npy"
        if not tr_p.exists() or not (rdir / "val_scores.npy").exists():
            print(f"[skip] {name} missing", flush=True)
            continue
        tr_mm = np.load(tr_p, mmap_mode="r")
        tr_s = fc(np.asarray(tr_mm[rows], dtype=np.float32), m_f)
        v_s = fc(np.load(rdir / "val_scores.npy"), m_v)
        t_s = fc(np.load(rdir / "test_scores.npy"), m_t)
        tr_acc += w * tr_s
        v_acc += w * v_s
        t_acc += w * t_s
        w_sum += w
        print(f"  + {name:4s} (w={w:.2f}) | tr533 std={tr_s.std():.3f} | val std={v_s.std():.3f} | test std={t_s.std():.3f}", flush=True)

    tr_p = (tr_acc / w_sum).astype(np.float32)
    v_p = (v_acc / w_sum).astype(np.float32)
    t_p = (t_acc / w_sum).astype(np.float32)
    nd = ndcg_by_group(y_v, v_p, m_v, (None,))["ndcg"].mean()
    qa = qsm_loss_np(v_p, y_v, m_v, m_v > 0)
    print(f"SAVED prior_v9_muon | val NDCG={nd:.6f} QSM={qa:.5f} | std tr={tr_p.std():.3f} v={v_p.std():.3f} t={t_p.std():.3f} ({100*t_p.std()/v_p.std():.1f}%)", flush=True)
    np.save(a.out_dir / "prior_533k.npy", tr_p)
    np.save(a.out_dir / "prior_val.npy", v_p)
    np.save(a.out_dir / "prior_test.npy", t_p)


if __name__ == "__main__":
    main()
