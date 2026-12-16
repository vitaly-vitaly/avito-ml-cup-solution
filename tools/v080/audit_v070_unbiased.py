#!/usr/bin/env python3
"""v080 Step 2: Unbiased (Zero Collider Bias!) Audit of ALL v060 & v070 Assets + CPU FT_reg Benchmark.

Key discovery from Step 1:
  - `CLEAN75` (`~feed_has(y==1 & in_test_hist)`) conditions on the LABEL `y`, creating severe Berkson
    collider bias (`P(y=1 | in_th=1, CLEAN75=1) == 0.0000`!), artificially penalizing ALL popularity-
    correlated signals (`-3.4s` to `-19.6s`) and driving `v070`'s `dfr=+16.82%` Public LB regression!
  - Here we audit ALL existing v060 & v070 assets strictly on UNBIASED metrics:
      1. CLONE-48K (48,951 exact-test-density randomized train feeds, 0 val labels!)
      2. ALL_VAL (14,423), LATE_VAL (4,340), M>80, ~FUT (X-only), X-COLD (X-only feed fresh>=50%),
         PUB/PRIV feed-size weighted NDCG, QSM, QSM_late, Hit@1
      3. `test_pub` flip physics (flips, df5, dcp, dfr) + freshness-neutralized `v16`/`v17`!
  - Plus benchmarks exact CPU speed of `FT_reg_GOLD5` on `MT18`, `NI2_E60`, `SLATE`, `DCN_E60`, `SIM_E34`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
D45 = Path("/data/avito_v045")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    vstic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    tf5 = np.load(F32 / "test_f5.npy").astype(np.float32)
    tstic = np.load(NN / "test/st_ic.npy").astype(np.int32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    toff = np.r_[0, np.cumsum(tm, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0
    m80_v = vm > 80

    # Feed-size weights matching Public and Private test distributions
    pub_f = tts_f <= np.quantile(tts_f, 0.30)
    bins = np.array([0, 20, 40, 60, 80, 100, 130, 170, 220, 10000])
    vb = np.clip(np.digitize(vm, bins) - 1, 0, len(bins) - 2)
    h_val = np.bincount(vb, minlength=len(bins) - 1).astype(np.float64)
    h_pub = np.bincount(np.clip(np.digitize(tm[pub_f], bins) - 1, 0, len(bins) - 2), minlength=len(bins) - 1).astype(np.float64)
    h_prv = np.bincount(np.clip(np.digitize(tm[~pub_f], bins) - 1, 0, len(bins) - 2), minlength=len(bins) - 1).astype(np.float64)
    wp = (h_pub / h_pub.sum()) / np.maximum(h_val / h_val.sum(), 1e-6)
    wr = (h_prv / h_prv.sum()) / np.maximum(h_val / h_val.sum(), 1e-6)
    w_pub = wp[vb]; w_pub /= w_pub.sum()
    w_prv = wr[vb]; w_prv /= w_prv.sum()

    fin_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    fin_t = np.load(SCR60 / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    wcp60_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    panel_t = np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy").astype(np.float64)
    wcp0_t = panel_t[:, 19]
    v13_t = panel_t[:, 20]
    has_v = np.abs(wcp60_v) > 1e-8
    has_t = np.abs(wcp0_t) > 1e-8
    # Reconstruct exact wcp60_t
    panel_v = np.load(SCR60 / "clean_anchors/val_gen10_final_panel.npy").astype(np.float64)
    sc13 = float(panel_v[has_v, 19].std()) / max(float(panel_v[has_v, 20].std()), 1e-8)
    w60_vr = 0.65 * panel_v[:, 19] + 0.35 * panel_v[:, 20] * sc13
    w60_tr = 0.65 * wcp0_t + 0.35 * v13_t * sc13
    f60 = float(wcp60_v[has_v].std()) / max(float(w60_vr[has_v].std()), 1e-8)
    wcp60_t = w60_tr * f60
    assert np.allclose(w60_vr * f60, wcp60_v, atol=1e-4)

    nofut_f = (np.add.reduceat(has_v.astype(np.int32), voff[:-1]) == 0)
    cold_f = (np.add.reduceat((vstic == 0).astype(np.float64), voff[:-1]) / vm) >= 0.50

    def flip_physics(cand_t: np.ndarray):
        flips = 0; df5_s = 0.0; dcp_s = 0.0; dfr_s = 0.0
        for f in np.flatnonzero(pub_f):
            s, e = int(toff[f]), int(toff[f + 1])
            i0 = s + int(np.argmax(fin_t[s:e]))
            i1 = s + int(np.argmax(cand_t[s:e]))
            if i0 != i1:
                flips += 1
                df5_s += float(tf5[i1] - tf5[i0])
                dcp_s += float(wcp60_t[i1] - wcp60_t[i0])
                dfr_s += float(int(tstic[i1] == 0) - int(tstic[i0] == 0))
        if flips == 0:
            return 0, 0.0, 0.0, 0.0
        return flips, df5_s / flips, dcp_s / flips, 100.0 * dfr_s / flips

    base_nd = ndcg_by_group(vy, fin_v, vm, (None,))["ndcg"]
    base_q = float(qsm_loss_np(fin_v, vy, vm, all_v))
    base_ql = float(qsm_loss_np(fin_v, vy, vm, late_v))
    base_h1 = hit_at_1(vy, fin_v, vm, all_v)
    base_pub = float(np.sum(w_pub * base_nd))
    base_prv = float(np.sum(w_prv * base_nd))
    print(f"[REF v060_FINAL] ALL={base_nd.mean():.5f} PUB={base_pub:.5f} PRV={base_prv:.5f} LA={base_nd[late_v].mean():.5f} M80={base_nd[m80_v].mean():.5f} ~F={base_nd[nofut_f].mean():.5f} Q={base_q:.5f} Ql={base_ql:.5f} H1={base_h1:.5f}", flush=True)

    def eval_pair(nm: str, cv: np.ndarray, ct: np.ndarray):
        nd = ndcg_by_group(vy, cv, vm, (None,))["ndcg"]
        dq = float(qsm_loss_np(cv, vy, vm, all_v)) - base_q
        dql = float(qsm_loss_np(cv, vy, vm, late_v)) - base_ql
        dh1 = hit_at_1(vy, cv, vm, all_v) - base_h1
        dpub = float(np.sum(w_pub * nd)) - base_pub
        dprv = float(np.sum(w_prv * nd)) - base_prv
        fl, df5, dcp, dfr = flip_physics(ct)
        print(f"  {nm:30s} | dALL={nd.mean()-base_nd.mean():+.5f} dPUB={dpub:+.5f} dPRV={dprv:+.5f} dLA={nd[late_v].mean()-base_nd[late_v].mean():+.5f} dM80={nd[m80_v].mean()-base_nd[m80_v].mean():+.5f} dQ={dq:+.5f} dQl={dql:+.5f} dH1={dh1:+.5f} | fl={fl:3d} df5={df5:+.3f} dcp={dcp:+.3f} dfr={dfr:+5.1f}%", flush=True)

    # 1. Test INDIVIDUAL v070 assets cleanly on top of v060_FINAL (keeping nocp/cp scale preserved!)
    print("\n=== 1. INDIVIDUAL v070 ASSETS ON TOP OF EXACT v060_FINAL ===", flush=True)
    nocp_v = fin_v - wcp60_v
    nocp_t = fin_t - wcp60_t
    nocp_sd = float(nocp_v.std())

    probes = [
        ("S1_LGB_384_Full (w=0.05)", SCR70 / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", SCR70 / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy", 0.05, False),
        ("S1_XGB_384_Full (w=0.05)", SCR70 / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", SCR70 / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy", 0.05, False),
        ("S1_LGB_274_Pop  (w=0.05)", SCR70 / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", SCR70 / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy", 0.05, False),
        ("R11_LGB_g16v3   (w=0.05)", SCR70 / "r11_v070_orth/val_R11_LGB_Full_g16v3.npy", SCR70 / "r11_v070_orth/test_R11_LGB_Full_g16v3.npy", 0.05, False),
        ("R12_XGB_g16v3   (w=0.05)", SCR70 / "r11_v070_orth/val_R12_XGB_Full_g16v3.npy", SCR70 / "r11_v070_orth/test_R12_XGB_Full_g16v3.npy", 0.05, False),
        ("CLONE48K_Geo_LGB(w=0.10)", SCR70 / "clone48k_universal_sniper/val_clone48k_geo_lgb.npy", SCR70 / "clone48k_universal_sniper/test_clone48k_geo_lgb.npy", 0.10, True),
        ("CLONE48K_Geo_ET (w=0.10)", SCR70 / "clone48k_universal_sniper/val_clone48k_geo_et.npy", SCR70 / "clone48k_universal_sniper/test_clone48k_geo_et.npy", 0.10, True),
        ("CLONE48K_Geo_CB (w=0.10)", SCR70 / "clone48k_universal_sniper/val_clone48k_geo_cb.npy", SCR70 / "clone48k_universal_sniper/test_clone48k_geo_cb.npy", 0.10, True),
        ("CLONE48K_UnivEns(w=0.10)", SCR70 / "clone48k_universal_sniper/val_clone48k_univ_ens.npy", SCR70 / "clone48k_universal_sniper/test_clone48k_univ_ens.npy", 0.10, True),
        ("R13_NH_LGB      (w=0.12)", SCR70 / "r13_nh_v070/val_r13_lgb.npy", SCR70 / "r13_nh_v070/test_r13_lgb.npy", 0.12, True),
        ("R13_NH_ET       (w=0.12)", SCR70 / "r13_nh_v070/val_r13_et.npy", SCR70 / "r13_nh_v070/test_r13_et.npy", 0.12, True),
        ("NeuralMeta_K128 (w=0.25)", SCR70 / "neural_meta_v070_v070_solo_k128/val_oof_delta.npy", SCR70 / "neural_meta_v070_v070_solo_k128/test_delta.npy", 0.25, True),
        ("NeuralMLP_K128  (w=0.25)", SCR70 / "neural_mlp_v070_v070_solo_k128/val_oof_delta.npy", SCR70 / "neural_mlp_v070_v070_solo_k128/test_delta.npy", 0.25, True),
    ]
    for nm, vp, tp, w, is_delta in probes:
        if not (vp.exists() and tp.exists()):
            continue
        av = fc(np.load(vp).astype(np.float64), vm)
        at = fc(np.load(tp).astype(np.float64), tm)
        if not is_delta:
            sd = max(float(av.std()), 1e-8)
            av = av / sd * nocp_sd
            at = at / sd * nocp_sd
        nv = nocp_v + w * av
        nt = nocp_t + w * at
        sc_n = nocp_sd / max(float(nv.std()), 1e-8)
        eval_pair(nm, nv * sc_n + wcp60_v, nt * sc_n + wcp60_t)

    # 2. Test FRESHNESS-NEUTRALIZED CP v16/v17 swap!
    print("\n=== 2. FRESHNESS-NEUTRALIZED CP SWAP (v17/v16 vs wcp60) ===", flush=True)
    v17_v = np.load(SCR70 / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(SCR70 / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)
    v16_v = np.load(SCR70 / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    v16_t = np.load(SCR70 / "cplg_v16_master/test_v16_master_lgb.npy").astype(np.float64)
    v14_v = 0.55 * np.load(SCR60 / "outputs/counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCR60 / "outputs/counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_t = 0.55 * np.load(SCR60 / "outputs/counter_v14_gen10/test_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCR60 / "outputs/counter_v14_gen10/test_V13_CB_QSM.npy").astype(np.float64)

    wcp_sd = float(wcp60_v[has_v].std())
    # Match (fresh, warm) means of any CP candidate on has_fut rows to wcp60's exact (fresh, warm) means!
    def align_cp_fresh(cv_raw, ct_raw, neutralize: bool):
        cv = np.where(has_v, cv_raw, 0.0)
        ct = np.where(has_t, ct_raw, 0.0)
        fac = wcp_sd / max(float(cv[has_v].std()), 1e-8)
        cv *= fac; ct *= fac
        if neutralize:
            # Align fresh & warm means on val AND test separately to match wcp60's exact fresh/warm means!
            for fr_m, arr_ref, arr_new in [
                (has_v & (vstic == 0), wcp60_v, cv),
                (has_v & (vstic > 0), wcp60_v, cv),
                (has_t & (tstic == 0), wcp60_t, ct),
                (has_t & (tstic > 0), wcp60_t, ct),
            ]:
                arr_new[fr_m] += (arr_ref[fr_m].mean() - arr_new[fr_m].mean())
        return cv, ct

    for lbl, r_v, r_t, neut in [
        ("v14_35% raw", 0.65 * wcp60_v + 0.35 * v14_v * (wcp_sd / v14_v[has_v].std()), 0.65 * wcp60_t + 0.35 * v14_t * (wcp_sd / v14_v[has_v].std()), False),
        ("v17_30% raw", 0.70 * wcp60_v + 0.30 * v17_v * (wcp_sd / v17_v[has_v].std()), 0.70 * wcp60_t + 0.30 * v17_t * (wcp_sd / v17_v[has_v].std()), False),
        ("v17_30% FRESH-NEUTRAL", 0.70 * wcp60_v + 0.30 * v17_v * (wcp_sd / v17_v[has_v].std()), 0.70 * wcp60_t + 0.30 * v17_t * (wcp_sd / v17_v[has_v].std()), True),
        ("v14+v17_40% FRESH-NEUTRAL", 0.60 * wcp60_v + 0.15 * v14_v * (wcp_sd / v14_v[has_v].std()) + 0.25 * v17_v * (wcp_sd / v17_v[has_v].std()),
                                      0.60 * wcp60_t + 0.15 * v14_t * (wcp_sd / v14_v[has_v].std()) + 0.25 * v17_t * (wcp_sd / v17_v[has_v].std()), True),
    ]:
        cv_cp, ct_cp = align_cp_fresh(r_v, r_t, neut)
        eval_pair(lbl, nocp_v + cv_cp, nocp_t + ct_cp)

    # 3. CLONE-48K LEADERBOARD OF ALL SAVED ZERO-VAL-LABEL MODELS!
    print("\n=== 3. CLONE-48K (48,951 FEEDS, 0 VAL LABELS) LEADERBOARD ===", flush=True)
    tg = SCR70 / "transgraph_v1"
    m292 = np.load(tg / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(tg / "train_292k_y.npy").astype(np.int8)
    ws = np.load(tg / "train_292k_win_shard.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    ho_m = m292[ho_f]
    ho_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    ho_y = y292[ho_rows]
    ho_pr = np.load(tg / "train_292k_l6m6_prior.npy")[ho_rows].astype(np.float64)
    ho_all = ho_m > 0
    nd_pr = ndcg_by_group(ho_y, ho_pr, ho_m, (None,))["ndcg"].mean()
    q_pr = float(qsm_loss_np(ho_pr, ho_y, ho_m, ho_all))
    print(f"  [CLONE-48K BASE L6+M6]        NDCG={nd_pr:.5f} | QSM={q_pr:.5f} (n_feeds={len(ho_m):,}, n_rows={len(ho_y):,})", flush=True)
    for lbl, p, add_pr in [
        ("S1_LGB_384_Full_g16v3", SCR70 / "s1_gbdt_384/clone48k_S1_LGB_384_Full_g16v3.npy", False),
        ("S1_XGB_384_Full_g16v3", SCR70 / "s1_gbdt_384/clone48k_S1_XGB_384_Full_g16v3.npy", False),
        ("S1_LGB_274_Poplight", SCR70 / "s1_gbdt_384/clone48k_S1_LGB_274_Poplight.npy", False),
        ("L6M6 + R11_LGB_g16v3", SCR70 / "r11_v070_orth/clone48k_R11_LGB_Full_g16v3.npy", True),
        ("L6M6 + R12_XGB_g16v3", SCR70 / "r11_v070_orth/clone48k_R12_XGB_Full_g16v3.npy", True),
        ("L6M6 + v16_Master", SCR70 / "cplg_v16_master/clone48k_v16_master_lgb.npy", True),
        ("L6M6 + v17_BP2_ENS3", SCR70 / "cplg_v17_bp2_ens3/clone48k_v17_bp2_ens3.npy", True),
    ]:
        if not p.exists():
            continue
        arr = np.load(p).astype(np.float64)
        sc = (ho_pr + arr) if add_pr else arr
        nd = ndcg_by_group(ho_y, sc, ho_m, (None,))["ndcg"].mean()
        q = float(qsm_loss_np(sc, ho_y, ho_m, ho_all))
        print(f"  {lbl:30s} NDCG={nd:.5f} ({nd-nd_pr:+.5f}) | QSM={q:.5f} ({q-q_pr:+.5f})", flush=True)

    # 4. BENCHMARK CPU FT_reg SPEED ON MT18 (8.8MB) & NI2_E60 (58MB)!
    print(f"\n=== 4. CPU FT_reg SPEED BENCHMARK (24 THREADS, {time.time()-t0:.1f}s) ===", flush=True)
    torch.set_num_threads(24)
    sys.path.insert(0, str(SCR60))
    from avito.muon_tabr_ranker import FastSplit, plan_bucket_batches
    from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras
    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    for nm, ck_p in [
        ("MT18 (8.8MB)", D45 / "MT18_edge_g16_pfdclean_s972/last.pt"),
        ("NI2_E60 (58MB)", SCR60 / "outputs/ni2_full_g4_e60/best_qsm.pt"),
        ("SLATE (35MB)", SCR60 / "outputs/slatepair_v2_g4_e52/best_qsm.pt"),
        ("DCN_E60 (42MB)", SCR60 / "outputs/dcn_v2_g4_e60/best_qsm.pt"),
    ]:
        if not ck_p.exists():
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        view = ck["cfg"]["view_name"]
        val_sp = FastSplit("val", view, NN, ROOT / "data/competition", D45 / "hivaze_feats",
                           F32, Path("/data/avito_v042/global16"), torch.device("cpu"))
        model = load_ranker_with_extras(ck, 0, phi_knots, torch.device("cpu"))
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5)
        plan = plan_bucket_batches(val_sp.feed_sizes, np.arange(len(vm)), 4096, 64, True, np.random.default_rng(42))
        # Warmup 1 step, time 5 steps
        for i in range(6):
            if i == 1:
                tb = time.time()
            b = val_sp.gather(plan[i])
            d = model.dense_features(b)
            sc = model(b, d)
            loss = sc.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        dt = time.time() - tb
        n_feeds_5 = sum(len(plan[i]) for i in range(1, 6))
        fps = n_feeds_5 / dt
        print(f"  [{nm:16s}] {fps:6.1f} feeds/s -> 1 fold (3 ep x 11.5k feeds) = {3*11538/fps/60:5.1f} min | 5 folds = {5*3*11538/fps/60:5.1f} min", flush=True)
        del val_sp, model, opt

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
