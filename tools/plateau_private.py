"""Plateau audit, step 5 (H2): which gains survive private-like conditions?

Private (70% of the final score) has a short remaining horizon (mean 29.6h -> few future f5 observations) and
staler popularity inputs (11.2 days). Inside val, day 24 (rem_h 0-24h, has_fut 4.7-10%, popularity 2 days staler)
is the closest labelled proxy; day 22 (rem_h 48-72h, has_fut 14%) resembles public (rem_h mean 77h).

For every ladder step, every v052a component and a poplight-share sweep, report the gain on day 22 vs day 24
and the interaction (day24 - day22) with a user-clustered SE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.audit_v047b_gate import combine_mt_fzsd
from tools.plateau_lib import base, fc, ld, load_mt, mt_names, ndcg_feed, paired, segments

OUT = Path("runs/plateau_audit")
DCN = "DCN1_full_g16_d256_tabm16_g6_s991"
POP = ("MT2_poplight_s952", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958")


def main() -> None:
    B = base()
    m_v, m_t, y = B["m_v"], B["m_t"], B["y_v"]
    seg = segments(B)
    d22, d24 = seg["day 22"], seg["day 24"]
    cl = B["cl"]
    nd_l = np.load(OUT / "nd_ladder.npy")
    names_l = ["B0", "B0'", "B1", "L2", "L3", "L4", "L5", "L6"]
    res = {"ladder": {}, "v052a": {}, "poplight": {}}

    def report(tag, d, store):
        a = paired(d[d22], cluster=cl[d22])
        b = paired(d[d24], cluster=cl[d24])
        ia = b[0] - a[0]
        ise = float(np.hypot(a[1], b[1]))
        mp = paired(d, w=B["w_priv"], cluster=cl)
        store[tag] = dict(d22=a, d24=b, inter=(ia, ise), privmix=mp)
        print(f"{tag:40s} day22 {a[0]:+.5f}±{a[1]:.5f} | day24 {b[0]:+.5f}±{b[1]:.5f} | d24-d22 {ia:+.5f}±{ise:.5f} | privmix {mp[0]:+.5f}±{mp[1]:.5f}", flush=True)

    print(f"feeds: day22={d22.sum()} day24={d24.sum()}")
    print("== ladder steps ==")
    for a, b in ((2, 0), (3, 2), (4, 3), (5, 4), (6, 5), (6, 2)):
        report(f"{names_l[a]} - {names_l[b]}", nd_l[a] - nd_l[b], res["ladder"])

    names = mt_names()
    M = {k: load_mt(k) for k in names}
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    s1_44 = fc(ld("A_s1_44a_v").astype(np.float64), m_v)
    s1_std = float(s1_44.std())
    rv, wcp, s2 = ld("rv_v").astype(np.float64), ld("wcp_v").astype(np.float64), ld("v049_s2_o").astype(np.float64)

    def build_s1(w):
        vo, _, _ = combine_mt_fzsd(M, w, m_v, m_t, ftw=0.50)
        s = 0.15 * s1_44 + 0.85 * vo * (s1_std / vo.std())
        return s * (s1_std / s.std())

    s1_49 = build_s1(w49)
    ref = ndcg_feed(y, s1_49 + rv + wcp + s2, m_v)
    print("== v052a components, one at a time on v049 (Stage-2 held) ==")
    w_d4 = {**w49, "MT7_full_luo_d256_3L_g2_s957": 0.0, "MT3_full_luo_pseudo_g2_s953": 0.085, "MT4_full_luo_knots_g2_s954": 0.115, DCN: 0.04}
    report("+4% DCN1 in pool", ndcg_feed(y, build_s1(w_d4) + rv + wcp + s2, m_v) - ref, res["v052a"])
    dvo, _, _ = combine_mt_fzsd(M, {DCN: 1.0}, m_v, m_t, ftw=0.50)
    dvo *= s1_std / dvo.std()
    hr = np.repeat(B["h_v"], m_v)
    w44 = np.where(hr == 0, 0.55, np.where(hr <= 15, 0.30, 0.0))
    wd = np.where(hr == 0, 0.0, np.where(hr <= 15, 0.18, np.where(hr <= 60, 0.15, 0.0)))
    s1_h = (1 - w44 - wd) * s1_49 + w44 * s1_44 + wd * dvo
    report("H-gate (v052a weights)", ndcg_feed(y, s1_h + rv + wcp + s2, m_v) - ref, res["v052a"])
    act = ld("lg_act_v")
    lg = np.zeros(len(y))
    for k, w in {"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.18, "LG_LGB_BCE": 0.18, "LG_CB_QSM_d6": 0.42}.items():
        d = ld(f"LG_{k}__val").astype(np.float64)
        lg += w * d * (0.056 / d[act].std())
    report("LIVE-GRAPH a=0.45", ndcg_feed(y, s1_49 + rv + wcp + s2 + 0.45 * lg, m_v) - ref, res["v052a"])
    b3 = ld("b3_v").astype(np.float64)
    ev = 1e3 * B["hits_v"] - 3.0 * B["neg_v"]
    report("B3 ChA 0.75 (eval incl. hits)", ndcg_feed(y, s1_49 + rv + wcp + s2 + ev + 0.75 * b3, m_v) - ndcg_feed(y, s1_49 + rv + wcp + s2 + ev, m_v), res["v052a"])
    lg_cov = {"day22": float(act[np.repeat(d22, m_v)].mean()), "day24": float(act[np.repeat(d24, m_v)].mean())}
    print("LIVE-GRAPH active-row share:", lg_cov)
    res["lg_cov"] = lg_cov

    print("== poplight share sweep (Stage-1 pool only re-weighted; rest of v049 held) ==")
    pop_now = sum(w49[k] for k in POP) / sum(v for v in w49.values() if v > 0)
    for share in (0.0, 0.15, 0.30, 0.45, 0.60):
        full_keys = [k for k, v in w49.items() if v > 0 and k not in POP]
        fsum = sum(w49[k] for k in full_keys)
        psum = sum(w49[k] for k in POP)
        w = {k: w49[k] / fsum * (1 - share) for k in full_keys}
        w.update({k: w49[k] / psum * share for k in POP})
        report(f"poplight share {share:.2f} (v049={pop_now:.2f})", ndcg_feed(y, build_s1(w) + rv + wcp + s2, m_v) - ref, res["poplight"])
    (OUT / "private_proxy.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
