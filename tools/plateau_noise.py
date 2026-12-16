"""Plateau audit, step 3: how big is the public-board noise between our near-copy submissions?

Label-redraw simulation (no test labels used): clicks are redrawn from calibrated v049 probabilities
(calibrated on val labels exactly as the ItemEB prior), conditioned on >=1 click per feed, and every stored
submission parquet is scored on the exact public (first 30% by time) and private feeds.
The SD over redraws of a paired difference is the board's click-noise SE for that pair.

Sanity check: the same redraw on val must reproduce the real val NDCG level of v049.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from tools.plateau_lib import base, ld, ndcg_feed, offsets

OUT = Path("runs/plateau_audit")
SUBS = {
    "v046c": ("v046c_8mt_fzsd_mt8pop_ft50_fj9_5pcen", 0.4021327),
    "v047a": ("v047a_10mt_gen3_pre2_fzsd_fj10bp_physcp", 0.4017429),
    "v047b": ("v047b_9mt12_cond40_b3cat8_lapeb_splitneg", 0.4020144),
    "v048a": ("v048a_8mt_cp72v11fj11_ftb5frcen_b3_freshnocp", 0.4015000),
    "v048b": ("v048b_9mt_exactv046c_plus_mt13_edge_g16_pfd", 0.4016973),
    "v049": ("v049_10mt_edge_pfdclean", 0.4023123),
    "v050": ("v050_cpu_breakthrough", 0.4022217),
    "v051": ("v051_gen6_muontabrv2_dcn", 0.4021516),
    "v052a": ("v052a_livegraph4p_dcn4_hgate", 0.4021004),
    "v052": ("v052_livegraph5p_dcn4_hgate", None),
}
N_SIM = 400


def disc_from_scores(s: np.ndarray, m: np.ndarray) -> np.ndarray:
    nf = len(m)
    fid = np.repeat(np.arange(nf), m)
    order = np.lexsort((-s, fid))
    off = offsets(m)
    rank = np.empty(len(s), np.int64)
    rank[order] = np.arange(len(s)) - np.repeat(off[:-1], m)
    return (1.0 / np.log2(rank + 2.0)).astype(np.float32)


def sample_clicks(p: np.ndarray, m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    off = offsets(m)
    y = rng.random(len(p)) < p
    for _ in range(30):
        k = np.add.reduceat(y.astype(np.int64), off[:-1])
        bad = np.flatnonzero(k == 0)
        if len(bad) == 0:
            break
        rows = np.concatenate([np.arange(off[f], off[f + 1]) for f in bad])
        y[rows] = rng.random(len(rows)) < p[rows]
    k = np.add.reduceat(y.astype(np.int64), off[:-1])
    for f in np.flatnonzero(k == 0):  # force one click proportional to p
        pr = p[off[f]:off[f + 1]]
        y[off[f] + rng.choice(len(pr), p=pr / pr.sum())] = True
    return y


def ndcg_from_disc(y: np.ndarray, g: np.ndarray, m: np.ndarray, cdisc: np.ndarray) -> np.ndarray:
    off = offsets(m)
    dcg = np.add.reduceat(y * g, off[:-1])
    k = np.add.reduceat(y.astype(np.int64), off[:-1])
    return dcg / cdisc[k]


def main() -> None:
    B = base()
    m_v, m_t, y_v = B["m_v"], B["m_t"], B["y_v"]
    vc = ld("v049_s1_vo").astype(np.float64) + ld("rv_v") + ld("wcp_v") + ld("v049_s2_o")
    tc = ld("v049_s1_to").astype(np.float64) + ld("rv_t") + ld("wcp_t") + ld("v049_s2_t")
    mu_rv, mu_rt = ld("A_mu_rv").astype(np.float64), ld("A_mu_rt").astype(np.float64)
    cal = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0] * vc + w[1] * mu_rv + w[2]) - y_v * (w[0] * vc + w[1] * mu_rv + w[2])), [1.0, 0.5, -3.5], method="BFGS").x
    p_v = expit(cal[0] * vc + cal[1] * mu_rv + cal[2])
    p_t = expit(cal[0] * tc + cal[1] * mu_rt + cal[2])
    cdisc = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(max(m_v.max(), m_t.max()))) + 2.0))]
    rng = np.random.default_rng(1)

    # sanity: redraw on val; temper within-feed sharpness until the redraw reproduces the real val level
    g_v = disc_from_scores(vc, m_v)
    real = ndcg_feed(y_v, vc, m_v).mean()
    from tools.plateau_lib import fc as _fc
    vcc, tcc = _fc(vc, m_v), _fc(tc, m_t)
    vmean, tmean = vc - vcc, tc - tcc
    best = None
    for temp in (1.0, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35):
        c2 = minimize(lambda w: np.mean(np.logaddexp(0.0, temp * cal[0] * vcc + w[0] * vmean + w[1] * mu_rv + w[2])
                                        - y_v * (temp * cal[0] * vcc + w[0] * vmean + w[1] * mu_rv + w[2])), [cal[0], cal[1], cal[2]], method="BFGS").x
        pv = expit(temp * cal[0] * vcc + c2[0] * vmean + c2[1] * mu_rv + c2[2])
        sims = [ndcg_from_disc(sample_clicks(pv, m_v, rng), g_v, m_v, cdisc).mean() for _ in range(12)]
        print(f"  temper={temp:.2f}: redraw val NDCG={np.mean(sims):.5f} (real {real:.5f}) clicks/feed={pv.sum()/len(m_v):.3f}", flush=True)
        if best is None or abs(np.mean(sims) - real) < abs(best[0] - real):
            best = (np.mean(sims), temp, c2)
    _, temp, c2 = best
    p_v = expit(temp * cal[0] * vcc + c2[0] * vmean + c2[1] * mu_rv + c2[2])
    p_t = expit(temp * cal[0] * tcc + c2[0] * tmean + c2[1] * mu_rt + c2[2])
    sims = [best[0]]
    print(f"calibration sanity (val): real v049 val NDCG={real:.5f}, tempered redraw={best[0]:.5f} at temper={temp}; "
          f"mean clicks/feed real={y_v.sum()/len(m_v):.3f} model={p_v.sum()/len(m_v):.3f}", flush=True)

    # align submissions to cached test row order
    fid_t = np.repeat(ld("feed_id_test"), m_t).astype(np.int32)
    iid_t = ld("item_id_test").astype(np.int32)
    key = pl.DataFrame({"feed_id": fid_t, "item_id": iid_t, "row": np.arange(len(fid_t))})
    G = {}
    for k, (fn, _) in SUBS.items():
        p = Path(f"runs/submissions/{fn}.parquet")
        if not p.exists():
            continue
        j = key.join(pl.read_parquet(p), on=["feed_id", "item_id"], how="left").sort("row")
        s = j["score"].to_numpy().astype(np.float64)
        assert np.isfinite(s).all(), k
        G[k] = disc_from_scores(s, m_t)
    pub_f = B["pub_f"]
    off_t = offsets(m_t)
    res = {"cal": cal.tolist(), "val_sanity": dict(real=float(real), redraw=float(np.mean(sims)))}
    for part, fmask in (("pub", pub_f), ("priv", ~pub_f)):
        rows = np.concatenate([np.arange(off_t[f], off_t[f + 1]) for f in np.flatnonzero(fmask)])
        mp = m_t[fmask]
        pp = p_t[rows]
        nd = {k: [] for k in G}
        for _ in range(N_SIM):
            y = sample_clicks(pp, mp, rng)
            for k in G:
                nd[k].append(ndcg_from_disc(y, G[k][rows], mp, cdisc).mean())
        nd = {k: np.array(v) for k, v in nd.items()}
        res[part] = {k: dict(mean=float(v.mean()), sd=float(v.std())) for k, v in nd.items()}
        res[part + "_pairs"] = {}
        print(f"\n[{part}] {fmask.sum()} feeds; single-file click-noise sd: " + ", ".join(f"{k}={v.std():.5f}" for k, v in nd.items()))
        print(f"{'pair':16s} {'paired SE':>10s} {'obs LB delta':>13s} {'z':>6s}")
        for a, b in [("v049", "v046c"), ("v050", "v049"), ("v051", "v049"), ("v052a", "v049"), ("v052", "v049"), ("v047b", "v046c"),
                     ("v048a", "v046c"), ("v048b", "v046c"), ("v047a", "v046c"), ("v052a", "v046c")]:
            if a not in nd or b not in nd:
                continue
            d = nd[a] - nd[b]
            obs = (SUBS[a][1] - SUBS[b][1]) if (SUBS[a][1] and SUBS[b][1]) else None
            res[part + "_pairs"][f"{a}-{b}"] = dict(se=float(d.std()), obs=obs)
            z = f"{obs/d.std():+6.2f}" if (obs is not None and part == "pub") else ""
            print(f"{a+'-'+b:16s} {d.std():10.5f} {obs if obs is not None else float('nan'):+13.7f} {z}")
    # rank-level disagreement between submissions on public feeds
    (OUT / "noise.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
