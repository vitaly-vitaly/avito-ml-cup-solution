#!/usr/bin/env python3
"""Export 100% ZERO-VAL-LABEL Multi-Family Stage-1 + Physics Score Panel (val & test).

Every column uses strictly train-only Stage-1 scores (`tr_v / tr_t`) or zero-val-label
counter-physics / GBDT / live-physics components, so downstream neural meta-rankers
(Stage2SetTransformer & Top-32 Pairwise LambdaNDCG) have ZERO val/FWD label leakage!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.audit_and_build_v053 import TRUE_POPLIGHT_KEYS, load_all_assets

OUT = Path(__file__).resolve().parents[2] / "scratch/gpu_v060/s1_panel"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = load_all_assets()
    M = ctx["M"]
    names = []
    cols_v = []
    cols_t = []

    def add(nm: str, v: np.ndarray, t: np.ndarray):
        names.append(nm)
        cols_v.append(np.nan_to_num(v.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
        cols_t.append(np.nan_to_num(t.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))

    # 1. Legacy v044 anchor (MR3/DIR2/etc.)
    add("s1_44a", ctx["s1_44_v"], ctx["s1_44_t"])

    # 2. Every Stage-1 neural ranker (strictly train-only tr_v / tr_t!)
    pop_v, pop_t = [], []
    full_v, full_t = [], []
    ni_v, ni_t = [], []
    mt_v, mt_t = [], []
    all_v, all_t = [], []
    for k in sorted(M.keys()):
        tv, tt = M[k]["tr_v"].astype(np.float32), M[k]["tr_t"].astype(np.float32)
        add(f"tr_{k}", tv, tt)
        all_v.append(tv); all_t.append(tt)
        if k in TRUE_POPLIGHT_KEYS:
            pop_v.append(tv); pop_t.append(tt)
        else:
            full_v.append(tv); full_t.append(tt)
        if k.startswith("NI"):
            ni_v.append(tv); ni_t.append(tt)
        elif k.startswith("MT"):
            mt_v.append(tv); mt_t.append(tt)

    # 3. Cross-family uncertainty & disagreement features (huge non-linear signal!)
    Av = np.stack(all_v, axis=1)
    At = np.stack(all_t, axis=1)
    add("s1_tr_mean", Av.mean(1), At.mean(1))
    add("s1_tr_std", Av.std(1), At.std(1))
    add("s1_tr_range", Av.max(1) - Av.min(1), At.max(1) - At.min(1))
    add("s1_tr_p90_p10", np.quantile(Av, 0.9, axis=1) - np.quantile(Av, 0.1, axis=1),
                         np.quantile(At, 0.9, axis=1) - np.quantile(At, 0.1, axis=1))
    if pop_v and full_v:
        mpv, mpt = np.mean(pop_v, axis=0), np.mean(pop_t, axis=0)
        mfv, mft = np.mean(full_v, axis=0), np.mean(full_t, axis=0)
        add("s1_poplight_mean", mpv, mpt)
        add("s1_full_mean", mfv, mft)
        add("s1_full_minus_pop", mfv - mpv, mft - mpt)
    if ni_v and mt_v:
        add("s1_ni_minus_mt", np.mean(ni_v, axis=0) - np.mean(mt_v, axis=0),
                              np.mean(ni_t, axis=0) - np.mean(mt_t, axis=0))

    # 4. Orthogonal GBDT residuals (R292_v6_ORTH) + Counter-Physics (wcp0, v12_bp, fj12_zb)
    add("rv0", ctx["rv0"][0], ctx["rv0"][1])
    for nm in sorted(ctx["r6_parts"].keys()):
        add(f"r6_{nm}", ctx["r6_parts"][nm][0], ctx["r6_parts"][nm][1])
    add("wcp0", ctx["wcp0"][0], ctx["wcp0"][1])
    if ctx["v12_bp"] is not None:
        add("v12_bp", ctx["v12_bp"][0], ctx["v12_bp"][1])
        add("v12_minus_wcp0", ctx["v12_bp"][0] - ctx["wcp0"][0], ctx["v12_bp"][1] - ctx["wcp0"][1])
    if ctx["fj12_zb"] is not None:
        add("fj12_zb", ctx["fj12_zb"][0], ctx["fj12_zb"][1])

    # 5. Zero-Val-Label Live Physics components (stationary vs live split cleanly!)
    for nm in sorted(ctx["live"].keys()):
        add(f"live_{nm}", ctx["live"][nm][0], ctx["live"][nm][1])

    Xv = np.column_stack(cols_v).astype(np.float32)
    Xt = np.column_stack(cols_t).astype(np.float32)
    # Also save a PURE-STATIONARY subset (excluding live_* expanding-window components!)
    stat_idx = [i for i, nm in enumerate(names) if not nm.startswith("live_")]
    np.save(OUT / "val_s1_panel_all.npy", Xv)
    np.save(OUT / "test_s1_panel_all.npy", Xt)
    np.save(OUT / "val_s1_panel_stat.npy", Xv[:, stat_idx])
    np.save(OUT / "test_s1_panel_stat.npy", Xt[:, stat_idx])
    (OUT / "panel_names.json").write_text(json.dumps({
        "all": names,
        "stat": [names[i] for i in stat_idx],
    }, indent=2))
    print(f"[s1_panel DONE] all={Xv.shape}/{Xt.shape}, stat={len(stat_idx)} cols -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
