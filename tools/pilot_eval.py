"""Evaluate the CP-transductive FT pilot against runs/plateau_audit/pilot_gate.md (mechanical PASS/CLOSE)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.audit_v047b_gate import combine_mt_fzsd
from tools.plateau_lib import base, fc, ld, load_mt, mt_names, ndcg_feed, paired, segments

P = Path("runs/plateau_audit/pilot")
MT18 = "MT18_edge_g16_pfdclean_s972"


def main() -> None:
    B = base()
    m_v, m_t, y = B["m_v"], B["m_t"], B["y_v"]
    seg = segments(B)
    cl = B["cl"]
    arms = {a: fc(np.load(P / f"val_oof_{a}_s0.npy").astype(np.float64), m_v) for a in ("ctrl", "cp", "nocp") if (P / f"val_oof_{a}_s0.npy").exists()}
    tr = load_mt(MT18)["tr_v"]
    out = {}

    def cmp(tag, da, db):
        d = da - db
        r = {"all": paired(d, cluster=cl), "day22": paired(d[seg["day 22"]], cluster=cl[seg["day 22"]]),
             "day24": paired(d[seg["day 24"]], cluster=cl[seg["day 24"]])}
        out[tag] = r
        print(f"{tag:34s} all {r['all'][0]:+.5f}±{r['all'][1]:.5f} | day22 {r['day22'][0]:+.5f}±{r['day22'][1]:.5f} | day24 {r['day24'][0]:+.5f}±{r['day24'][1]:.5f}")
        return r

    nd_ft = {a: ndcg_feed(y, s, m_v) for a, s in arms.items()}
    nd_mix = {a: ndcg_feed(y, 0.5 * tr / tr.std() + 0.5 * s / s.std(), m_v) for a, s in arms.items()}
    print("member NDCG (FT OOF alone):", {a: round(float(v.mean()), 5) for a, v in nd_ft.items()}, " train-only:", round(float(ndcg_feed(y, tr, m_v).mean()), 5))
    print("member NDCG (50/50 with train-only):", {a: round(float(v.mean()), 5) for a, v in nd_mix.items()})
    primary = cmp("CP - CTRL (FT OOF, member)", nd_ft["cp"], nd_ft["ctrl"]) if {"cp", "ctrl"} <= arms.keys() else None
    cmp("CP - CTRL (50/50 mix, member)", nd_mix["cp"], nd_mix["ctrl"]) if primary else None
    third = cmp("CP - NOCP (FT OOF, member)", nd_ft["cp"], nd_ft["nocp"]) if {"cp", "nocp"} <= arms.keys() else None
    if "nocp" in arms and "ctrl" in arms:
        cmp("NOCP - CTRL (FT OOF, member)", nd_ft["nocp"], nd_ft["ctrl"])

    # pipeline check: swap MT18's FT branch inside v049 (Stage-2 held at v049 OOF)
    names = mt_names()
    M = {k: load_mt(k) for k in names}
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    s1_44 = fc(ld("A_s1_44a_v").astype(np.float64), m_v)
    rest = ld("rv_v").astype(np.float64) + ld("wcp_v") + ld("v049_s2_o")
    pipe = {}
    for a, s in arms.items():
        M[MT18] = {**M[MT18], "ft_v": s}
        vo, _, _ = combine_mt_fzsd(M, w49, m_v, m_t, ftw=0.50)
        s1 = 0.15 * s1_44 + 0.85 * vo * (s1_44.std() / vo.std())
        s1 = s1 * (s1_44.std() / s1.std())
        pipe[a] = ndcg_feed(y, s1 + rest, m_v)
    fourth = cmp("CP - CTRL (v049 pipeline)", pipe["cp"], pipe["ctrl"]) if primary else None

    if primary and third and fourth:
        mu, se = primary["all"]
        checks = {
            "1 gain>=0.0008 & z>=2": mu >= 0.0008 and mu / se >= 2,
            "2 positive both days": primary["day22"][0] > 0 and primary["day24"][0] > 0,
            "3 CP beats NOCP": third["all"][0] > 0,
            "4 pipeline >= 0": fourth["all"][0] >= 0,
        }
        verdict = "PASS" if all(checks.values()) else "CLOSE"
        print("\nGATE:", checks, "->", verdict)
        out["gate"] = dict(checks=checks, verdict=verdict)
    (P / "pilot_eval.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
