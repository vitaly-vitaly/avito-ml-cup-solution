"""Plateau audit, step 2: decompose v049 into a ladder from the simplest strong baseline and measure the noise floor.

Ladder (val, every val-trained part is out-of-fold):
  B0  MuonTabR pool only, train-only branch (hivaze-style pool, v049 member weights)
  B1  + 5-fold val fine-tune branch (50%)                       -> 'strongest simpler baseline'
  L2  + 15% legacy Stage-1 (SeqRanker/MegaV2/DeepInt, s1_44a)
  L3  + GBDT/LUPI/TSG residuals
  L4  + f5 Counter-Physics (cp5 + fj9)
  L5  + Stage-2 linear QSM (OOF)  == v049 val_clean
  L6  + later-feed hits / repeat negatives (eval overlay only)
Outputs runs/plateau_audit/ladder.json and prints tables.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.audit_v047b_gate import combine_mt_fzsd
from tools.plateau_lib import base, fc, ld, load_mt, mt_names, ndcg_feed, paired, segments

OUT = Path("runs/plateau_audit")


def main() -> None:
    B = base()
    m_v, m_t, y = B["m_v"], B["m_t"], B["y_v"]
    names = mt_names()
    M = {k: load_mt(k) for k in names}
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    s1_44 = fc(ld("A_s1_44a_v").astype(np.float64), m_v)
    s1_std = float(s1_44.std())

    tr_vo, _, _ = combine_mt_fzsd(M, w49, m_v, m_t, ftw=0.0)
    mt_vo, _, _ = combine_mt_fzsd(M, w49, m_v, m_t, ftw=0.50)
    eq8 = {k: 1.0 for k in names[:8]}
    eq_vo, _, _ = combine_mt_fzsd(M, eq8, m_v, m_t, ftw=0.50)
    s1_vo = ld("v049_s1_vo").astype(np.float64)
    rv = ld("rv_v").astype(np.float64)
    wcp = ld("wcp_v").astype(np.float64)
    s2 = ld("v049_s2_o").astype(np.float64)
    ev = 1e3 * B["hits_v"] - 3.0 * B["neg_v"]

    sc = s1_std / mt_vo.std()
    ladder = [
        ("B0 MT pool, train-only", tr_vo),
        ("B0' MT8 equal-weight +FT", eq_vo),
        ("B1 MT pool +FT (simple baseline)", mt_vo * sc),
        ("L2 +15% legacy Stage-1", s1_vo),
        ("L3 +GBDT/LUPI/TSG residuals", s1_vo + rv),
        ("L4 +f5 Counter-Physics", s1_vo + rv + wcp),
        ("L5 +Stage-2 QSM = v049 val", s1_vo + rv + wcp + s2),
        ("L6 +hits/neg overlay", s1_vo + rv + wcp + s2 + ev),
    ]
    nds = {k: ndcg_feed(y, s, m_v) for k, s in ladder}
    seg = segments(B)
    res = {"levels": {}, "steps": {}, "segments": {}}
    print(f"{'level':36s} {'NDCG':>8s} {'pubmix':>8s} {'privmix':>8s}")
    for k, _ in ladder:
        nd = nds[k]
        res["levels"][k] = dict(all=float(nd.mean()), pub=float(np.average(nd, weights=B["w_pub"])), priv=float(np.average(nd, weights=B["w_priv"])))
        print(f"{k:36s} {nd.mean():8.5f} {res['levels'][k]['pub']:8.5f} {res['levels'][k]['priv']:8.5f}")
    keys = [k for k, _ in ladder]
    steps = [(keys[2], keys[0]), (keys[2], keys[1]), (keys[3], keys[2]), (keys[4], keys[3]), (keys[5], keys[4]), (keys[6], keys[5]), (keys[7], keys[6]), (keys[6], keys[2])]
    print(f"\n{'step':62s} {'dALL':>9s} {'SE':>7s} {'z':>6s} {'dPriv':>9s} {'SE':>7s} | per-feed sd")
    for a, b in steps:
        d = nds[a] - nds[b]
        mu, se = paired(d, cluster=B["cl"])
        mp, sp = paired(d, w=B["w_priv"], cluster=B["cl"])
        tag = f"{a.split(' ')[0]} - {b.split(' ')[0]}"
        res["steps"][tag] = dict(d=mu, se=se, z=mu / se, d_priv=mp, se_priv=sp, sd_feed=float(d.std()))
        print(f"{a[:28]:28s} vs {b[:30]:30s} {mu:+9.5f} {se:7.5f} {mu/se:6.1f} {mp:+9.5f} {sp:7.5f} | {d.std():.4f}")

    print(f"\n{'segment':14s} {'share':>6s} {'B1':>8s} {'L5':>8s} | " + " ".join(f"{s:>16s}" for s in ("L2-B1", "L3-L2", "L4-L3", "L5-L4", "L5-B1")))
    for sname, msk in seg.items():
        row = dict(share=float(msk.mean()), B1=float(nds[keys[2]][msk].mean()), L5=float(nds[keys[6]][msk].mean()))
        cells = []
        for a, b, t in ((3, 2, "L2-B1"), (4, 3, "L3-L2"), (5, 4, "L4-L3"), (6, 5, "L5-L4"), (6, 2, "L5-B1")):
            mu, se = paired(nds[keys[a]][msk] - nds[keys[b]][msk], cluster=B["cl"][msk])
            row[t] = (mu, se)
            cells.append(f"{mu:+.5f}±{se:.5f}")
        res["segments"][sname] = row
        print(f"{sname:14s} {msk.mean():6.3f} {row['B1']:8.5f} {row['L5']:8.5f} | " + " ".join(f"{c:>16s}" for c in cells))

    # Where do both still fail: rank of the clicked item and its properties
    off = B["off_v"]
    fid = np.repeat(np.arange(len(m_v)), m_v)
    for k in (keys[2], keys[6]):
        s = dict(ladder)[k]
        order = np.lexsort((y, -s, fid))
        rank = np.empty(len(y), np.int64)
        rank[order] = np.arange(len(y)) - np.repeat(off[:-1], m_v)
        pct = rank / np.repeat(m_v, m_v)
        pos = y == 1
        fr = B["fr_v"]
        print(f"\n[{k}] clicked items: median rank pct={np.median(pct[pos]):.3f}; top-1 share={np.mean(rank[pos]==0):.4f};"
              f" bottom-half share={np.mean(pct[pos]>0.5):.4f}")
        print(f"   cold (no train stats) clicks: share of clicks={fr[pos].mean():.3f} (share of rows {fr.mean():.3f});"
              f" median pct cold={np.median(pct[pos & fr]):.3f} warm={np.median(pct[pos & ~fr]):.3f};"
              f" has_fut clicks pct={np.median(pct[pos & B['has_v']]):.3f} vs no-fut {np.median(pct[pos & ~B['has_v']]):.3f}")
        res[f"fail_{k.split(' ')[0]}"] = dict(med_pct=float(np.median(pct[pos])), top1=float(np.mean(rank[pos] == 0)),
                                             cold_click_share=float(fr[pos].mean()), med_pct_cold=float(np.median(pct[pos & fr])),
                                             med_pct_warm=float(np.median(pct[pos & ~fr])))
    # loss mass: share of total (1 - NDCG) by segment for L5
    loss = 1 - nds[keys[6]]
    res["loss_share"] = {s: float(loss[msk].sum() / loss.sum()) for s, msk in seg.items()}
    print("\nShare of total NDCG loss (L5):", {s: round(v, 3) for s, v in res["loss_share"].items()})
    np.save(OUT / "nd_ladder.npy", np.stack([nds[k] for k in keys]))
    (OUT / "ladder.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
