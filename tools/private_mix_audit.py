"""Exact Public-Mix & Private-Mix (6x4 Feed-Size x Cold-Share Reweighted) Validator + v046b Forensic Audit!"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.make_sub_v043 import cv_user_qsm, fc

NN = Path("artifacts/nn")
D45 = Path("/data/avito_v045")
CACHE = D45 / "private_mix_weights.npz"

SIZE_EDGES = np.array([10, 25, 50, 100, 200], dtype=np.float64)
COLD_EDGES = np.array([0.15, 0.30, 0.45], dtype=np.float64)


def get_mix_weights(m_v: np.ndarray, m_t: np.ndarray, pub_r: np.ndarray) -> dict[str, np.ndarray]:
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    tr_ci = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_hi = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    v_ci = np.load(NN / "val/item_id.npy")
    t_ci = np.load(NN / "test/item_id.npy")
    n_it = max(int(tr_ci.max()), int(tr_hi.max()), int(v_ci.max()), int(t_ci.max())) + 1
    seen = np.zeros(n_it, dtype=bool)
    for a in (tr_ci, tr_hi):
        for s in range(0, len(a), 50_000_000):
            seen[a[s : s + 50_000_000]] = True
    v_cold = ~seen[v_ci]
    t_cold = ~seen[t_ci]
    v_offs = np.cumsum(np.r_[0, m_v[:-1]])
    t_offs = np.cumsum(np.r_[0, m_t[:-1]])
    v_cs = np.add.reduceat(v_cold.astype(np.float64), v_offs) / m_v
    t_cs = np.add.reduceat(t_cold.astype(np.float64), t_offs) / m_t
    pub_f = pub_r[t_offs]

    def cells(sz, cs):
        return np.searchsorted(SIZE_EDGES, sz, side="left") * 4 + np.searchsorted(COLD_EDGES, cs, side="left")

    vc = cells(m_v, v_cs)
    tc = cells(m_t, t_cs)
    vs = np.bincount(vc, minlength=24) / len(vc)
    out = {"v_cs": v_cs, "t_cs": t_cs, "pub_f": pub_f}
    for part, mask in [("pub", pub_f), ("priv", ~pub_f)]:
        ps = np.bincount(tc[mask], minlength=24) / mask.sum()
        w = ps[vc] / np.maximum(vs[vc], 1e-12)
        out[part] = w / w.mean()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **out)
    return out


def wstats(d: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    if w is None:
        return float(d.mean()), float(d.std() / np.sqrt(len(d)))
    mu = float(np.average(d, weights=w))
    ne = float((w.sum() ** 2) / (w ** 2).sum())
    return mu, float(np.sqrt(np.average((d - mu) ** 2, weights=w) / ne))


def main():
    A = load_v044a_assets()
    y_v, m_v, m_t, pub_r = A["y_v"], A["m_v"], A["m_t"], A["pub_r"]
    has_v, has_t = A["has_v"], A["has_t"]
    W = get_mix_weights(m_v, m_t, pub_r)
    v_cs, t_cs, pub_f = W["v_cs"], W["t_cs"], W["pub_f"]
    w_pub, w_priv = W["pub"], W["priv"]
    print(f"Cold share (item never in train cand OR hist): val={v_cs.mean():.4f} | test_pub={t_cs[pub_f].mean():.4f} | test_priv={t_cs[~pub_f].mean():.4f}", flush=True)

    names = [
        "MT1_full_luo_s951",
        "MT2_poplight_s952",
        "MT3_full_luo_pseudo_g2_s953",
        "MT4_full_luo_knots_g2_s954",
        "MT5_full_g16_knots_g2_s955",
    ]
    M = {k: load_mt(k, m_v, m_t) for k in names}

    print("\n=== Single Models: Plain Val vs Public-Mix vs Private-Mix (tr vs 50/50 FT) ===", flush=True)
    for k in names:
        nd_tr = ndcg_by_group(y_v, M[k]["tr_v"], m_v, (None,))["ndcg"]
        s50 = 0.5 * (M[k]["tr_v"] / M[k]["tr_v"].std() + M[k]["ft_v"] / M[k]["ft_v"].std())
        nd_50 = ndcg_by_group(y_v, s50, m_v, (None,))["ndcg"]
        dv, sv = wstats(nd_50 - nd_tr)
        dp, sp = wstats(nd_50 - nd_tr, w_pub)
        dr, sr = wstats(nd_50 - nd_tr, w_priv)
        p_tr = float(np.average(nd_tr, weights=w_pub))
        r_tr = float(np.average(nd_tr, weights=w_priv))
        p_50 = float(np.average(nd_50, weights=w_pub))
        r_50 = float(np.average(nd_50, weights=w_priv))
        print(
            f"  {k:28s} | tr: v={nd_tr.mean():.5f} pub={p_tr:.5f} priv={r_tr:.5f} "
            f"| 50/50: v={nd_50.mean():.5f} pub={p_50:.5f} priv={r_50:.5f} "
            f"| dFT: v={dv:+.5f} pub={dp:+.5f} priv={dr:+.5f}+-{sr:.5f}",
            flush=True,
        )

    # Pure Stage-1 comparisons (including feed-size poplight rule!)
    def combine_mt(wts, ftw=0.50, pop_short_boost=0.0):
        # Optional feed-size rule: on m<50, add pop_short_boost to MT2_poplight and scale others down!
        m_row = np.repeat(m_v, m_v)
        vo = np.zeros(len(y_v), dtype=np.float64)
        for k, w in wts.items():
            s = (1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std())
            if pop_short_boost > 0.0:
                if k == "MT2_poplight_s952":
                    wk = np.where(m_row < 50, w + pop_short_boost, w)
                else:
                    scale = (1.0 - (wts["MT2_poplight_s952"] + pop_short_boost)) / (1.0 - wts["MT2_poplight_s952"])
                    wk = np.where(m_row < 50, w * scale, w)
                vo += wk * s
            else:
                vo += w * s
        return fc(vo, m_v)

    w46a = dict(MT1_full_luo_s951=0.24, MT2_poplight_s952=0.24, MT3_full_luo_pseudo_g2_s953=0.25, MT4_full_luo_knots_g2_s954=0.27)
    s_ref = combine_mt(w46a, 0.50)
    nd_ref = ndcg_by_group(y_v, s_ref, m_v, (None,))["ndcg"]
    print(f"\n=== Pure MuonTabR Stage-1 vs v046a MT4 (val={nd_ref.mean():.5f} pub={np.average(nd_ref,weights=w_pub):.5f} priv={np.average(nd_ref,weights=w_priv):.5f}) ===", flush=True)
    for tag, wts, ftw, psb in [
        ("v046a_MT4 ft=0.00      ", w46a, 0.00, 0.0),
        ("v046a_MT4 ft=0.35      ", w46a, 0.35, 0.0),
        ("v046a_MT4 m<50 pop+0.15", w46a, 0.50, 0.15),
        ("MT5=0.15 pop=0.25      ", dict(MT1_full_luo_s951=0.18, MT2_poplight_s952=0.25, MT3_full_luo_pseudo_g2_s953=0.20, MT4_full_luo_knots_g2_s954=0.22, MT5_full_g16_knots_g2_s955=0.15), 0.50, 0.0),
        ("MT5=0.20 pop=0.25      ", dict(MT1_full_luo_s951=0.17, MT2_poplight_s952=0.25, MT3_full_luo_pseudo_g2_s953=0.18, MT4_full_luo_knots_g2_s954=0.20, MT5_full_g16_knots_g2_s955=0.20), 0.50, 0.0),
        ("MT5=0.35 (v046b)       ", dict(MT1_full_luo_s951=0.14, MT2_poplight_s952=0.18, MT3_full_luo_pseudo_g2_s953=0.16, MT4_full_luo_knots_g2_s954=0.17, MT5_full_g16_knots_g2_s955=0.35), 0.50, 0.0),
        ("MT5=0.20 m<50 pop+0.15 ", dict(MT1_full_luo_s951=0.17, MT2_poplight_s952=0.25, MT3_full_luo_pseudo_g2_s953=0.18, MT4_full_luo_knots_g2_s954=0.20, MT5_full_g16_knots_g2_s955=0.20), 0.50, 0.15),
    ]:
        s = combine_mt(wts, ftw, psb)
        nd = ndcg_by_group(y_v, s, m_v, (None,))["ndcg"]
        dv, sv = wstats(nd - nd_ref)
        dp, sp = wstats(nd - nd_ref, w_pub)
        dr, sr = wstats(nd - nd_ref, w_priv)
        print(
            f"  {tag:24s} | val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f} | QSM={qsm_loss_np(s, y_v, m_v, m_v>0):.5f}",
            flush=True,
        )

    # Full-stack v046a vs v046b under plain_val, pub_mix, priv_mix!
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_std = float(s1_44_v.std())
    fj9_v_raw = np.load(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy").astype(np.float64)
    fj9_v = np.where(has_v, fj9_v_raw - fj9_v_raw[has_v].mean(), 0.0)
    cp_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v

    def full_nd(wts, a_mt, ftw=0.50, psb=0.0):
        mt = combine_mt(wts, ftw, psb)
        s1 = (1.0 - a_mt) * s1_44_v + a_mt * (mt * (s1_std / float(mt.std())))
        s1 *= s1_std / float(s1.std())
        bc = s1 + A["resid44a_v"] + 0.95 * cp_v
        be = bc + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        o1, _ = cv_user_qsm(be, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
        o2, _ = cv_user_qsm(be, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
        s2 = fc(0.55 * o1 + 0.45 * o2, m_v)
        return ndcg_by_group(y_v, bc + s2, m_v, (None,))["ndcg"], ndcg_by_group(y_v, be + s2, m_v, (None,))["ndcg"]

    print("\n=== Full Stack: v046a (0.401854) vs v046b (0.401990) vs Balanced MT5 under Pub/Priv Mix ===", flush=True)
    nd46a_c, _ = full_nd(w46a, 0.78)
    for tag, wts, am, psb in [
        ("v046b (MT5=0.35 a=0.85)", dict(MT1_full_luo_s951=0.14, MT2_poplight_s952=0.18, MT3_full_luo_pseudo_g2_s953=0.16, MT4_full_luo_knots_g2_s954=0.17, MT5_full_g16_knots_g2_s955=0.35), 0.85, 0.0),
        ("MT5=0.20 pop=0.25 a=0.80", dict(MT1_full_luo_s951=0.17, MT2_poplight_s952=0.25, MT3_full_luo_pseudo_g2_s953=0.18, MT4_full_luo_knots_g2_s954=0.20, MT5_full_g16_knots_g2_s955=0.20), 0.80, 0.0),
        ("MT5=0.20 m<50+0.15 a=0.80", dict(MT1_full_luo_s951=0.17, MT2_poplight_s952=0.25, MT3_full_luo_pseudo_g2_s953=0.18, MT4_full_luo_knots_g2_s954=0.20, MT5_full_g16_knots_g2_s955=0.20), 0.80, 0.15),
    ]:
        nd_c, _ = full_nd(wts, am, 0.50, psb)
        dv, sv = wstats(nd_c - nd46a_c)
        dp, sp = wstats(nd_c - nd46a_c, w_pub)
        dr, sr = wstats(nd_c - nd46a_c, w_priv)
        print(f"  {tag:26s} | val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)


if __name__ == "__main__":
    main()
