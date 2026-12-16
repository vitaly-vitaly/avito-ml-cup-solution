#!/usr/bin/env python3
"""Fast (<20s, <=4 threads, <4GB RAM) forensic check:
1. Exact staleness/parity of hivaze_feats (ctx21, luo5, covis3, xp_imp_c50) & g16 across val / test_pub / test_priv.
2. Exact empirical f5 latency physics (dt = 0..48h, BOTH up AND dn!) on 292k randomized train feeds (~25k+ clicks!).
3. Complete leaderboard of ALL saved Stage-1 models (tr vs ft) on ALL, CLEAN75, LATE, QSM, warm/fresh, has_fut!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
D45 = Path("/data/avito_v045")
D42 = Path("/data/avito_v042")
SCRATCH = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    # 1. Inspect hivaze_feats & g16 parity across val, test_pub, test_priv
    print("=== 1. HIVAZE_FEATS & G16 STALENESS AUDIT (VAL vs TEST_PUB vs TEST_PRIV) ===", flush=True)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    pub_r = np.repeat(tts_f <= np.quantile(tts_f, 0.30), tm)
    tday = (np.repeat(tts_f, tm) + 3 * 3600) // 86400
    d_last = tday == tday.max()

    hf = D45 / "hivaze_feats"
    for name in sorted([p.name for p in (hf / "val").iterdir() if p.suffix == ".npy"]):
        vp = hf / "val" / name
        tp = hf / "test" / name
        if not tp.exists():
            continue
        va = np.load(vp, mmap_mode="r")
        ta = np.load(tp, mmap_mode="r")
        v0 = np.asarray(va, dtype=np.float32)
        t0_a = np.asarray(ta, dtype=np.float32)
        v_nz = float((np.abs(v0) > 1e-7).mean())
        tp_nz = float((np.abs(t0_a[pub_r]) > 1e-7).mean())
        tr_nz = float((np.abs(t0_a[~pub_r]) > 1e-7).mean())
        tl_nz = float((np.abs(t0_a[d_last]) > 1e-7).mean())
        print(f"  {name:24s} shape={str(v0.shape):16s} | nz%: val={100*v_nz:5.1f} pub={100*tp_nz:5.1f} priv={100*tr_nz:5.1f} d4={100*tl_nz:5.1f} | "
              f"mean: val={v0.mean():.3f} pub={t0_a[pub_r].mean():.3f} priv={t0_a[~pub_r].mean():.3f}")

    # g16
    vg16 = np.load(D42 / "global16/val_g16.npy", mmap_mode="r")
    tg16 = np.load(D42 / "global16/test_g16.npy", mmap_mode="r")
    print(f"  {'g16 (train-only)':24s} shape={str(vg16.shape):16s} | col0 nz%: val={100*(np.abs(vg16[:,0])>1e-7).mean():5.1f} "
          f"pub={100*(np.abs(tg16[pub_r,0])>1e-7).mean():5.1f} priv={100*(np.abs(tg16[~pub_r,0])>1e-7).mean():5.1f} d4={100*(np.abs(tg16[d_last,0])>1e-7).mean():5.1f}")

    # 2. Exact f5 latency physics on 292k randomized train feeds (HUGE sample, 10x val!)
    print("\n=== 2. EXACT EMPIRICAL f5 LATENCY PHYSICS ON RANDOMIZED TRAIN FEEDS (p_rand >= 0.80) ===", flush=True)
    prand = np.load(ROOT / "artifacts/random_feeds/train_adv.npy")
    tr_m = np.load(NN / "train/m.npy", mmap_mode="r")
    tr_ts_f = np.load(NN / "train/timestamp.npy", mmap_mode="r")
    # Pick high-purity randomized train feeds (p_rand >= 0.85, M >= 50)
    r_fidx = np.flatnonzero((prand >= 0.85) & (tr_m >= 50))
    print(f"  High-purity random train feeds (p_rand>=0.85, M>=50): {len(r_fidx):,}", flush=True)
    # Build row slices for first 40,000 feeds (exact ~1.5 test sizes, fast ~2s!)
    co_tr = np.r_[0, np.cumsum(np.asarray(tr_m, dtype=np.int64))]
    sel_f = r_fidx[:45000]
    m_sel = np.asarray(tr_m[sel_f], dtype=np.int32)
    ts_sel_f = np.asarray(tr_ts_f[sel_f], dtype=np.int64)
    # Gather item_id, target, f5 for these 45k feeds cleanly in a single sequential pass over memmaps
    tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_f5_mm = np.load(F32 / "train_f5.npy", mmap_mode="r")
    tot_r = int(m_sel.sum())
    s_iid = np.empty(tot_r, dtype=np.int32)
    s_y = np.empty(tot_r, dtype=np.int8)
    s_f5 = np.empty(tot_r, dtype=np.float32)
    s_ts = np.repeat(ts_sel_f, m_sel)
    cur = 0
    for f in sel_f:
        a, b = int(co_tr[f]), int(co_tr[f + 1])
        ln = b - a
        s_iid[cur:cur+ln] = tr_iid_mm[a:b]
        s_y[cur:cur+ln] = tr_y_mm[a:b]
        s_f5[cur:cur+ln] = tr_f5_mm[a:b]
        cur += ln
    print(f"  Gathered {tot_r:,} rows ({int(s_y.sum()):,} clicks) in {time.time()-t0:.1f}s", flush=True)

    # Sort by (item_id, ts)
    o = np.lexsort((s_ts, s_iid))
    si = s_iid[o]; st = s_ts[o]; sf5 = s_f5[o]; sy = s_y[o]
    same = (si[1:] == si[:-1])
    dt = st[1:] - st[:-1]
    df5 = sf5[1:] - sf5[:-1]
    up = df5 > 1e-6
    dn = df5 < -1e-6
    chg = np.abs(df5) > 1e-6
    warm = (sf5[:-1] > 0.02) & (sf5[:-1] < 0.97)
    cold = (sf5[:-1] > 0.001) & (sf5[:-1] <= 0.02)  # exact 1/62 bin!
    print("  [RANDOM TRAIN WARM] exact dt bins (minutes): y=1 vs y=0 up/dn/chg rates:")
    for lo_m, hi_m in [(0, 0.1), (0.1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 35), (35, 60), (60, 120), (120, 240), (240, 480), (480, 1440)]:
        mk = same & warm & (dt >= lo_m * 60) & (dt < hi_m * 60)
        m1 = mk & (sy[:-1] == 1)
        m0 = mk & (sy[:-1] == 0)
        if m1.sum() >= 10:
            u1, u0 = up[m1].mean(), up[m0].mean()
            d1, d0 = dn[m1].mean(), dn[m0].mean()
            print(f"    dt=[{lo_m:5.1f},{hi_m:6.1f})m | n1={m1.sum():4d} n0={m0.sum():6d} | "
                  f"up: {u1:.4f}/{u0:.4f} (LR={u1/max(u0,1e-5):4.2f}) | "
                  f"dn: {d1:.4f}/{d0:.4f} (LR={d1/max(d0,1e-5):4.2f}) | "
                  f"flat: {(1-chg[m1]).mean():.4f}/{(1-chg[m0]).mean():.4f}")

    print("  [RANDOM TRAIN COLD 1/62] exact dt bins (minutes): y=1 vs y=0 up rate:")
    for lo_m, hi_m in [(0, 8), (8, 14), (14, 18), (18, 24), (24, 35), (35, 60), (60, 180), (180, 720)]:
        mk = same & cold & (dt >= lo_m * 60) & (dt < hi_m * 60)
        m1 = mk & (sy[:-1] == 1)
        m0 = mk & (sy[:-1] == 0)
        if m1.sum() >= 5:
            u1, u0 = up[m1].mean(), up[m0].mean()
            print(f"    dt=[{lo_m:4.0f},{hi_m:4.0f})m | n1={m1.sum():3d} n0={m0.sum():5d} | up: {u1:.4f}/{u0:.4f} (LR={u1/max(u0,1e-5):5.2f})")

    # 3. Quick Stage-1 Model Inventory & Quality Leaderboard (ALL vs CLEAN75 vs LATE vs QSM)
    print("\n=== 3. COMPLETE STAGE-1 MODEL LEADERBOARD (TR vs FT, ALL vs CLEAN75 vs LATE vs QSM) ===", flush=True)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))
    thiid = np.unique(np.load(NN / "test/history__item_id.npy").astype(np.int32))
    feed_thlk = np.add.reduceat(((vy == 1) & np.isin(viid, thiid)).astype(np.int32), voff[:-1]) > 0
    feed_clean = ~feed_thlk

    def eval_s1(label: str, path: Path):
        if not path.exists():
            return
        sc = fc(np.load(path).astype(np.float64), vm)
        nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sc, vy, vm, vm > 0))
        ql = float(qsm_loss_np(sc, vy, vm, late_v))
        qc = float(qsm_loss_np(sc, vy, vm, feed_clean))
        print(f"  {label:38s} | ALL={nd.mean():.5f} CLN={nd[feed_clean].mean():.5f} THL={nd[feed_thlk].mean():.5f} LA={nd[late_v].mean():.5f} | Q={q:.5f} Ql={ql:.5f} Qc={qc:.5f}")

    for lbl, p in [
        ("NI2_E60 (tr_qsm)", SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy"),
        ("NI2_E60 (+FT_GOLD4)", SCRATCH / "outputs/ftreg_gold4_ni2_e60/val_ft_scores.npy"),
        ("NI2_POP (tr_qsm)", SCRATCH / "outputs/gen9_ni2_poplight/val_scores_qsm.npy"),
        ("NI2_POP (+FT_base)", SCRATCH / "outputs/ftreg_base_ni2_poplight/val_ft_scores.npy"),
        ("SLATE_E52 (tr_qsm)", SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy"),
        ("SLATE_E52 (+FT_GOLD4)", SCRATCH / "outputs/ftreg_gold4_slate_e52/val_ft_scores.npy"),
        ("DCN_W1 (tr_qsm)", SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy"),
        ("DCN_E60 (tr_qsm)", SCRATCH / "outputs/dcn_v2_g4_e60/val_scores_qsm.npy"),
        ("DCN_E60 (+FT_base)", SCRATCH / "outputs/ftreg_base_dcn_v2_g4_e60/val_ft_scores.npy"),
        ("SIM_E34 (tr_qsm)", SCRATCH / "outputs/sim_qsm_g4_e34/val_scores_qsm.npy"),
        ("SIM_E34 (+FT_base)", SCRATCH / "outputs/ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy"),
        ("MT20_g6_d256 (tr_qsm)", D45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy"),
        ("MT22_pop_tabm8 (tr_qsm)", D45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores_qsm.npy"),
        ("MT18_edge_pfdclean (tr)", D45 / "MT18_edge_g16_pfdclean_s972/val_scores.npy"),
        ("MT18 (+FT_live_clean)", SCRATCH / "outputs/ftreg_live_mt18/val_ft_scores.npy"),
        ("MT5_g16_knots (tr)", D45 / "MT5_full_g16_knots_g2_s955/val_scores.npy"),
        ("MT5 (+orig_FT luo11!)", D45 / "FT_MT5_full_g16_knots_g2_s955/val_ft_scores.npy"),
        ("MT8_pop_pseudo (tr)", D45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy"),
        ("MT8 (+orig_FT luo11!)", D45 / "FT_MT8_poplight_pseudo_g2_s958/val_ft_scores.npy"),
        ("NI1_next (tr_qsm)", D45 / "Gen7_flagships/NI1_full_g16_next/val_scores_qsm.npy"),
        ("NI1 (+FT_reg)", D45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy"),
        ("NI3_next_deep (tr_qsm)", D45 / "Gen7_flagships/NI3_full_g16_next_deep/val_scores_qsm.npy"),
        ("NI3 (+FT_reg)", D45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy"),
        ("NI4_luo_d320 (tr_qsm)", D45 / "Gen7_flagships/NI4_full_luo_g16_next2_d320/val_scores_qsm.npy"),
        ("NI4 (+FT_reg)", D45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy"),
    ]:
        eval_s1(lbl, p)

    print(f"\nDone in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
