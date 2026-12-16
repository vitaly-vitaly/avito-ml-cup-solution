"""Plateau audit, step 7 (H2 follow-up): can Stage-2 be made to work on private-like (short-horizon) feeds?

Observation: v049's Stage-2 linear QSM gains ~+0.0012 on val feeds with 48-73h of the test window left
(public-like) and ~0 on feeds with <24h left (private-like; private mean 29.6h).

Arms, all with identical user-grouped 5-fold OOF (seed 42) on the same base (v049 up to Counter-Physics):
  S0  no Stage-2
  S1  pooled Stage-2 (v049 recipe)
  S2  horizon-split Stage-2: features X*[short] and X*[long] (separate weights per regime), same regs
  S3  pooled Stage-2 + short-regime-only re-fit (short feeds get weights fit only on short feeds)
Also reports XQ column coverage by horizon on val and test (does test-short look like val-short?).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from avito.seqrank import feed_hash_fold
from tools.make_sub_v043 import fit_qsm_w
from tools.plateau_lib import base, fc, ld, ndcg_feed, paired

OUT = Path("runs/plateau_audit")
SHORT_H = 24.0


def main() -> None:
    B = base()
    m_v, m_t, y = B["m_v"], B["m_t"], B["y_v"]
    XQv = ld("A_XQv").astype(np.float64)
    XQt = ld("A_XQt", mmap=True)
    base_v = ld("v049_s1_vo").astype(np.float64) + ld("rv_v") + ld("wcp_v")
    ev = base_v + 1e3 * B["hits_v"] - 3.0 * B["neg_v"]
    ts_v, ts_t = ld("timestamp_val").astype(np.int64), ld("timestamp_test").astype(np.int64)
    rem_v, rem_t = (ts_v.max() - ts_v) / 3600, (ts_t.max() - ts_t) / 3600
    short_f = rem_v < SHORT_H
    short_r = np.repeat(short_f, m_v)
    uid, fid = ld("user_id_val").astype(np.int64), ld("feed_id_val").astype(np.int64)
    folds = feed_hash_fold(np.where(uid > 0, uid, -1 - fid).astype(np.uint64), 5, seed=42)

    def oof(X, mask_f=None):
        o = np.zeros(len(y))
        for k in range(5):
            tr = folds != k
            if mask_f is not None:
                tr = tr & mask_f
            w1 = fit_qsm_w(ev, X, y, m_v, tr, 20000.0)
            w2 = fit_qsm_w(ev, X, y, m_v, tr, 30000.0)
            te = np.repeat(folds == k, m_v)
            o[te] = 0.55 * (X[te] @ w1) + 0.45 * (X[te] @ w2)
        return o

    s1 = oof(XQv)
    Xs = np.hstack([XQv * short_r[:, None], XQv * (~short_r)[:, None]])
    s2 = oof(Xs)
    s3_short = oof(XQv, mask_f=short_f)
    s3 = np.where(short_r, s3_short, s1)
    arms = {"S0 none": np.zeros(len(y)), "S1 pooled": s1, "S2 horizon-split": s2, "S3 short-only refit": s3}
    nds = {k: ndcg_feed(y, base_v + fc(v, m_v), m_v) for k, v in arms.items()}
    res = {}
    regs = {"short (<24h)": short_f, "long (>=48h)": ~short_f, "all": np.ones(len(m_v), bool)}
    print(f"{'arm':22s} " + " ".join(f"{r:>24s}" for r in regs))
    for k in arms:
        cells = []
        for r, msk in regs.items():
            mu, se = paired((nds[k] - nds["S0 none"])[msk], cluster=B["cl"][msk])
            res.setdefault(k, {})[r] = (mu, se)
            cells.append(f"{mu:+.5f}±{se:.5f}")
        print(f"{k:22s} " + " ".join(f"{c:>24s}" for c in cells))
    for a, b in (("S2 horizon-split", "S1 pooled"), ("S3 short-only refit", "S1 pooled")):
        mu, se = paired((nds[a] - nds[b])[short_f], cluster=B["cl"][short_f])
        res[f"{a} - {b} (short)"] = (mu, se)
        print(f"{a} vs {b} on short feeds: {mu:+.5f}±{se:.5f}")

    # feature coverage parity by horizon
    short_t = np.repeat(rem_t < SHORT_H, m_t)
    sub = np.arange(0, len(XQt), 7)
    Xt_s = np.asarray(XQt[sub])
    nz = lambda X: (np.abs(X) > 1e-6).mean(axis=0)  # noqa: E731
    cov = dict(val_short=nz(XQv[short_r]), val_long=nz(XQv[~short_r]), test_short=nz(Xt_s[short_t[sub]]), test_long=nz(Xt_s[~short_t[sub]]))
    dv = cov["val_long"] - cov["val_short"]
    top = np.argsort(-np.abs(dv))[:8]
    print("\nXQ columns whose coverage depends most on horizon (val long-short | test long-short):")
    for j in top:
        print(f"  col {j:3d}: val short {cov['val_short'][j]:.3f} long {cov['val_long'][j]:.3f} | test short {cov['test_short'][j]:.3f} long {cov['test_long'][j]:.3f}")
    res["coverage_top"] = {int(j): {k: float(v[j]) for k, v in cov.items()} for j in top}
    (OUT / "stage2_horizon.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
