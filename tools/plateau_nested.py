"""Plateau audit, step 4 (H1): are the v052a val gains real out-of-sample, or selection on val?

v052a's knobs (DCN share in the pool, 3-regime H-gate weights, LIVE-GRAPH alpha) were picked on the full val.
Our '5/5 seeds' only re-split Stage-2 folds; the knob choice itself is never held out.

Test: precompute per-feed NDCG for a grid that contains our search space; then, for R random
user-grouped half splits, pick the best knobs on half A and score them on half B (vs v049). The gap between
in-sample and out-of-sample gain is the selection optimism. Stage-2 is held at v049's OOF output for the grid
(selection only), and the chosen/preset configs are re-checked with a full Stage-2 refit.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from tools.audit_v047b_gate import combine_mt_fzsd
from tools.make_sub_v043 import fit_qsm_w
from tools.plateau_lib import base, fc, ld, load_mt, mt_names, ndcg_feed, paired

OUT = Path("runs/plateau_audit")
DCN = "DCN1_full_g16_d256_tabm16_g6_s991"
H0_GRID = [0.0, 0.15, 0.30, 0.45, 0.55, 0.70]
H1_GRID = list(itertools.product([0.0, 0.15, 0.30, 0.45], [0.0, 0.10, 0.18, 0.30]))  # (w44, wdcn) on 1<=H<=15
H2_GRID = [0.0, 0.08, 0.15, 0.25, 0.35]  # wdcn on 16<=H<=60
LG_A = [0.0, 0.20, 0.30, 0.45, 0.60]
DCN_W = [0.0, 0.04]


def main() -> None:
    B = base()
    m_v, m_t, y = B["m_v"], B["m_t"], B["y_v"]
    names = mt_names()
    M = {k: load_mt(k) for k in names}
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    w49_dcn4 = {**w49, "MT7_full_luo_d256_3L_g2_s957": 0.0, "MT3_full_luo_pseudo_g2_s953": 0.085, "MT4_full_luo_knots_g2_s954": 0.115, DCN: 0.04}
    s1_44 = fc(ld("A_s1_44a_v").astype(np.float64), m_v)
    s1_std = float(s1_44.std())

    def build_s1(w):
        vo, _, _ = combine_mt_fzsd(M, w, m_v, m_t, ftw=0.50)
        s = 0.15 * s1_44 + 0.85 * vo * (s1_std / vo.std())
        return s * (s1_std / s.std())

    S1 = {0.0: build_s1(w49), 0.04: build_s1(w49_dcn4)}
    dvo, _, _ = combine_mt_fzsd(M, {DCN: 1.0}, m_v, m_t, ftw=0.50)
    dvo = dvo * (s1_std / dvo.std())
    act = ld("lg_act_v")
    lgw = {"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.18, "LG_LGB_BCE": 0.18, "LG_CB_QSM_d6": 0.42}
    lg = np.zeros(len(y))
    for k, w in lgw.items():
        d = ld(f"LG_{k}__val").astype(np.float64)
        lg += w * d * (0.056 / d[act].std())
    rv, wcp, s2 = ld("rv_v").astype(np.float64), ld("wcp_v").astype(np.float64), ld("v049_s2_o").astype(np.float64)
    h = B["h_v"]
    hr = np.repeat(h, m_v)
    seg_f = np.select([h == 0, (h >= 1) & (h <= 15), (h >= 16) & (h <= 60)], [0, 1, 2], 3)

    ref = ndcg_feed(y, S1[0.0] + rv + wcp + s2, m_v)  # == v049 val_clean

    def gated(s1, w0, w44_1, wd_1, wd_2):
        w44 = np.where(hr == 0, w0, np.where(hr <= 15, w44_1, 0.0))
        wd = np.where(hr == 0, 0.0, np.where(hr <= 15, wd_1, np.where(hr <= 60, wd_2, 0.0)))
        return (1 - w44 - wd) * s1 + w44 * s1_44 + wd * dvo

    # per-feed NDCG table: ND[(dcn_w, lg_a)][segment][grid_index] -> per-feed vector (only feeds of that segment used)
    ND = {}
    n_eval = len(H1_GRID)
    for dw, la in itertools.product(DCN_W, LG_A):
        tabs = {0: [], 1: [], 2: [], 3: []}
        for i in range(n_eval):
            w0 = H0_GRID[i % len(H0_GRID)]
            w44_1, wd_1 = H1_GRID[i]
            wd_2 = H2_GRID[i % len(H2_GRID)]
            nd = ndcg_feed(y, gated(S1[dw], w0, w44_1, wd_1, wd_2) + rv + wcp + s2 + la * lg, m_v)
            if i < len(H0_GRID):
                tabs[0].append(nd)
            tabs[1].append(nd)
            if i < len(H2_GRID):
                tabs[2].append(nd)
            if i == 0:
                tabs[3].append(nd)
        ND[(dw, la)] = {s: np.stack(v) for s, v in tabs.items()}
        print(f"grid dcn_w={dw} lg_a={la} done", flush=True)

    preset = dict(dw=0.04, la=0.45, g0=H0_GRID.index(0.55), g1=H1_GRID.index((0.30, 0.18)), g2=H2_GRID.index(0.15))

    def cfg_nd(c):
        T = ND[(c["dw"], c["la"])]
        out = np.empty(len(m_v))
        for s, gi in ((0, c["g0"]), (1, c["g1"]), (2, c["g2"]), (3, 0)):
            msk = seg_f == s
            out[msk] = T[s][gi][msk]
        return out

    def select(mask):
        best, best_c = -1, None
        for dw, la in itertools.product(DCN_W, LG_A):
            T = ND[(dw, la)]
            c = dict(dw=dw, la=la)
            tot = 0.0
            for s, key in ((0, "g0"), (1, "g1"), (2, "g2"), (3, None)):
                msk = mask & (seg_f == s)
                sums = T[s][:, msk].sum(axis=1)
                gi = int(np.argmax(sums)) if key else 0
                if key:
                    c[key] = gi
                tot += sums[gi]
            if tot > best:
                best, best_c = tot, c
        return best_c

    nd_pre = cfg_nd(preset)
    mu, se = paired(nd_pre - ref, cluster=B["cl"])
    print(f"\nv052a knobs (preset), Stage-2 held at v049: full-val dALL={mu:+.5f}±{se:.5f}", flush=True)
    full_c = select(np.ones(len(m_v), bool))
    mu_f, se_f = paired(cfg_nd(full_c) - ref, cluster=B["cl"])
    print(f"best knobs on FULL val (in-sample): {full_c} dALL={mu_f:+.5f}±{se_f:.5f}")

    # repeated user-grouped half splits
    cl = B["cl"]
    _, inv = np.unique(cl, return_inverse=True)
    ins, oos, oos_pre = [], [], []
    rng = np.random.default_rng(0)
    for r in range(40):
        a = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((a, ~a), (~a, a)):
            c = select(A_)
            nd_c = cfg_nd(c)
            ins.append((nd_c - ref)[A_].mean())
            oos.append((nd_c - ref)[B_].mean())
            oos_pre.append((nd_pre - ref)[B_].mean())
    ins, oos = np.array(ins), np.array(oos)
    print(f"\nNested selection over {len(ins)} half-splits: in-sample gain={ins.mean():+.5f}  out-of-sample gain={oos.mean():+.5f}"
          f" (sd over splits {oos.std():.5f}); optimism={ins.mean()-oos.mean():+.5f}")

    # Full Stage-2 refit for preset vs v049 (single seed-42 user-fold CV, like v049)
    XQv = ld("A_XQv")
    hits, neg = B["hits_v"], B["neg_v"]
    from avito.seqrank import feed_hash_fold as fhf
    uid, fid = ld("user_id_val").astype(np.int64), ld("feed_id_val").astype(np.int64)
    keys = np.where(uid > 0, uid, -1 - fid).astype(np.uint64)

    def s2_oof(bv, seed=42):
        folds = fhf(keys, 5, seed=seed)
        ev = bv + 1e3 * hits - 3.0 * neg
        o = np.zeros(len(y))
        for k in range(5):
            w1 = fit_qsm_w(ev, XQv, y, m_v, folds != k, 20000.0)
            w2 = fit_qsm_w(ev, XQv, y, m_v, folds != k, 30000.0)
            te = np.repeat(folds == k, m_v)
            o[te] = 0.55 * (XQv[te] @ w1) + 0.45 * (XQv[te] @ w2)
        return fc(o, m_v)

    out = {"preset_s2fixed": [mu, se], "fullval_best": [mu_f, se_f, full_c], "nested": dict(ins=float(ins.mean()), oos=float(oos.mean()), oos_sd=float(oos.std()))}
    for seed in (42, 100):
        b49 = S1[0.0] + rv + wcp
        b52 = gated(S1[0.04], 0.55, 0.30, 0.18, 0.15) + rv + wcp + 0.45 * lg
        d = ndcg_feed(y, b52 + s2_oof(b52, seed), m_v) - ndcg_feed(y, b49 + s2_oof(b49, seed), m_v)
        mu2, se2 = paired(d, cluster=B["cl"])
        mp, sp = paired(d, w=B["w_pub"], cluster=B["cl"])
        out[f"preset_s2refit_seed{seed}"] = [mu2, se2, mp, sp]
        print(f"v052a stage-1 knobs, Stage-2 refit (seed {seed}): dALL={mu2:+.5f}±{se2:.5f}  dPubMix={mp:+.5f}±{sp:.5f}", flush=True)
    (OUT / "nested_v052a.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
