"""Build 8-Model MuonTabR Prior (0.4036+ val!) for 533k Counter-Physics v9 BP, Listwise QSM CP, & F5Traj v10 BP."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NN = Path("artifacts/nn")


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(x.astype(np.float64), st) / m, m)
    return (x.astype(np.float64) - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True, help="List of cache_name=run_dir=weight pairs")
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/teacher_members"))
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--out", type=Path, default=Path("runs/v045/prior_v9_8mt"))
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    feeds = np.load(a.feeds_533k)
    m_all = np.load(NN / "train/m.npy")
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    m_f = m_all[feeds]
    m_v = np.load(NN / "val/m.npy")
    m_t = np.load(NN / "test/m.npy")

    parsed = []
    for s in a.members:
        nm, rd, w = s.split("=")
        parsed.append((nm, Path(rd), float(w)))
    wsum = sum(w for _, _, w in parsed)
    parsed = [(nm, rd, w / wsum) for nm, rd, w in parsed]

    p_tr = np.zeros(len(rows), dtype=np.float64)
    p_v = np.zeros(int(m_v.sum()), dtype=np.float64)
    p_t = np.zeros(int(m_t.sum()), dtype=np.float64)
    for nm, rd, w in parsed:
        tr_s = fc(np.asarray(np.load(a.cache_dir / f"{nm}_fp16.npy", mmap_mode="r")[rows], dtype=np.float32), m_f)
        v_s = fc(np.load(rd / "val_scores.npy").astype(np.float32), m_v)
        t_s = fc(np.load(rd / "test_scores.npy").astype(np.float32), m_t)
        sd_tr = float(tr_s.std())
        sd_v = float(v_s.std())
        p_tr += w * (tr_s / sd_tr)
        p_v += w * (v_s / sd_v)
        p_t += w * (t_s / sd_v)
        print(f"  + {nm:8s} w={w:.3f} | std tr={sd_tr:.3f} v={sd_v:.3f} t={t_s.std():.3f}", flush=True)

    p_tr = fc(p_tr, m_f)
    p_v = fc(p_v, m_v)
    p_t = fc(p_t, m_t)
    np.save(a.out / "prior_533k.npy", p_tr.astype(np.float32))
    np.save(a.out / "prior_val.npy", p_v.astype(np.float32))
    np.save(a.out / "prior_test.npy", p_t.astype(np.float32))
    print(f"[prior_v9_8mt] SAVED to {a.out} | std 533k={p_tr.std():.4f} val={p_v.std():.4f} test={p_t.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
