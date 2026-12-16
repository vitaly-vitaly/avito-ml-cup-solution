"""Plateau audit, step 6 (H3): is the Stage-1 MuonTabR pool saturated?

Equal-weight pools of k members (train-only + FT branch, within-feed z pooling as in production) for random
subsets of the 10 MuonTabR members; NDCG of the pool alone and of the full v049 pipeline with the pool swapped in.
A fit NDCG(k) = a - b/k extrapolates the value of training more members (GPU compute).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from tools.plateau_lib import base, fc, fz, ld, load_mt, mt_names, ndcg_feed, paired

OUT = Path("runs/plateau_audit")


def main() -> None:
    B = base()
    m_v, y = B["m_v"], B["y_v"]
    names = [k for k in mt_names() if k.startswith("MT")]
    Z = {}
    for k in names:
        d = load_mt(k)
        Z[k] = (fz(d["tr_v"], m_v), fz(d["ft_v"], m_v))
    s1_44 = fc(ld("A_s1_44a_v").astype(np.float64), m_v)
    s1_std = float(s1_44.std())
    rv, wcp, s2 = ld("rv_v").astype(np.float64), ld("wcp_v").astype(np.float64), ld("v049_s2_o").astype(np.float64)

    def pool(keys):
        tr = fz(sum(Z[k][0] for k in keys) / len(keys), m_v)
        ft = fz(sum(Z[k][1] for k in keys) / len(keys), m_v)
        return fz(0.5 * tr + 0.5 * ft, m_v)

    def full(p):
        sd_target = float(ld("v049_s1_vo").std())
        s = 0.15 * s1_44 + 0.85 * p * (s1_std / p.std())
        s = s * (sd_target / s.std())
        return s + rv + wcp + s2

    rng = np.random.default_rng(0)
    res = {}
    allp = pool(names)
    nd_all_full = ndcg_feed(y, full(allp), m_v)
    for k in range(1, len(names) + 1):
        combos = list(itertools.combinations(names, k))
        if len(combos) > 24:
            combos = [combos[i] for i in rng.choice(len(combos), 24, replace=False)]
        a, b = [], []
        for c in combos:
            p = pool(c)
            a.append(ndcg_feed(y, p, m_v).mean())
            b.append(ndcg_feed(y, full(p), m_v).mean())
        res[k] = dict(pool=float(np.mean(a)), pool_sd=float(np.std(a)), full=float(np.mean(b)), full_sd=float(np.std(b)), n=len(combos))
        print(f"k={k:2d}  pool-only NDCG={np.mean(a):.5f} (sd {np.std(a):.5f})   full pipeline={np.mean(b):.5f} (sd {np.std(b):.5f})  n={len(combos)}", flush=True)
    ks = np.array(sorted(res))
    for lvl in ("pool", "full"):
        yk = np.array([res[k][lvl] for k in ks])
        X = np.column_stack([np.ones(len(ks)), -1.0 / ks])
        a_, b_ = np.linalg.lstsq(X[1:], yk[1:], rcond=None)[0]
        pred20 = a_ - b_ / 20
        res[f"fit_{lvl}"] = dict(a=float(a_), b=float(b_), pred10=float(a_ - b_ / 10), pred20=float(pred20), gain_10_to_20=float(b_ / 10 - b_ / 20))
        print(f"[{lvl}] fit a - b/k: asymptote {a_:.5f}, b={b_:.5f}; predicted gain from 10 -> 20 members: {b_/10 - b_/20:+.5f}")
    # member correlation (within-feed) as a diversity check
    C = np.corrcoef(np.stack([0.5 * Z[k][0] + 0.5 * Z[k][1] for k in names])[:, ::7])
    off = C[np.triu_indices(len(names), 1)]
    res["corr"] = dict(mean=float(off.mean()), min=float(off.min()), max=float(off.max()))
    print(f"member within-feed z correlation: mean {off.mean():.3f} min {off.min():.3f} max {off.max():.3f}")
    # leave-one-out member contributions on the full pipeline
    loo = {}
    for k in names:
        p = pool([x for x in names if x != k])
        d = nd_all_full - ndcg_feed(y, full(p), m_v)
        loo[k] = paired(d, cluster=B["cl"])
        print(f"  value of {k:36s} in 10-pool (full pipeline): {loo[k][0]:+.5f}±{loo[k][1]:.5f}")
    res["loo"] = loo
    (OUT / "scaling.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
