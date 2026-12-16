#!/usr/bin/env python3
"""Grandmaster Final 11-Gate Audit, 80-Split Nested Half-Split User-Grouped CV, 400-Sim Click-Redraw SE,
and Dual Morning Submission Generator (`v060_gen10_final_solo.parquet` & `v060_gen10_privshield.parquet`).

Hard safety invariants:
  - Strictly uses LB-proven `flat_v049` ItemEB (NEVER `fresh_nocp`!).
  - Strictly preserves exact `+1e3*hits_t - 3.0*neg_t_eff + 0.75*b3_t` overrides:
      assert (test_no_eb > 500.0).sum() == 197
      assert 108/108 hit feeds & 58/58 pub hits at rank 1.0, mean(sc[neg]) < 0.08
  - Verifies ALL 11 gates vs BOTH v053d (0.4030580 LB) AND v060m1 (0.4034557 LB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, load_all_assets, run_click_redraw_se
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, offsets, paired

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
NN = ROOT / "artifacts/nn"
V053D_SUB = ROOT / "runs/submissions/v053d_live_slg.parquet"
V060M1_SUB = ROOT / "runs/submissions/v060m1_r7_v13_golds2_lupi18_tx.parquet"
OUT_SOLO = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"
OUT_PRIV = ROOT / "runs/submissions/v060_gen10_privshield.parquet"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_meta_delta(out_dir: Path, base_v: np.ndarray, base_t: np.ndarray, m_v: np.ndarray, m_t: np.ndarray):
    vp = out_dir / "val_oof.npy"
    tp = out_dir / "test_pred.npy"
    if not (vp.exists() and tp.exists()):
        vp = out_dir / "val_scores.npy"
        tp = out_dir / "test_scores.npy"
    if not (vp.exists() and tp.exists()):
        return None
    dv = fc(np.load(vp).astype(np.float64) - base_v, m_v)
    dt = fc(np.load(tp).astype(np.float64) - base_t, m_t)
    return dv, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write, assert, and officially validate both morning submissions")
    ap.add_argument("--solo-pick", type=str, default=None, help="Optional explicit candidate name for Solo submission")
    ap.add_argument("--priv-pick", type=str, default=None, help="Optional explicit candidate name for PrivShield submission")
    ap.add_argument("--n-sim", type=int, default=400)
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_wcp_v = plateau_ld("wcp_v").astype(np.float64)

    # Exact references: v053d (0.4030580 LB) and v060m1 (0.4034557 LB)
    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)

    nd53 = ndcg_by_group(y_v, v53, m_v, (None,))["ndcg"]
    q53 = float(qsm_loss_np(v53, y_v, m_v, all_v))
    ql53 = float(qsm_loss_np(v53, y_v, m_v, late_v))
    h53 = hit_at_1(y_v, v53, m_v, all_v)

    nd1 = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    q1 = float(qsm_loss_np(m1_v, y_v, m_v, all_v))
    ql1 = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    h1 = hit_at_1(y_v, m1_v, m_v, all_v)

    print(f"[REF v053d (0.403058 LB)] ALL={nd53.mean():.5f} LATE={nd53[late_v].mean():.5f} Q={q53:.5f} Ql={ql53:.5f} H1={h53:.5f}", flush=True)
    print(f"[REF v060m1(0.403456 LB)] ALL={nd1.mean():.5f} LATE={nd1[late_v].mean():.5f} Q={q1:.5f} Ql={ql1:.5f} H1={h1:.5f}", flush=True)

    # Load Gen-10 Final Anchors
    solo_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    solo_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    priv_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_priv.npy").astype(np.float64)
    priv_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_priv.npy").astype(np.float64)

    # Load Top-64 Meta v3 neural deltas!
    meta_models = {}
    for mname in ("top64_v3_pair_tx_q40", "top64_v3_pair_tx_q65", "top64_v3_pair_mlp_q40", "top64_v3_pair_mlp_q65"):
        res = load_meta_delta(SCRATCH / "outputs" / mname, solo_v, solo_t, m_v, m_t)
        if res is not None:
            meta_models[mname] = res
            dv, dt = res
            nd = ndcg_by_group(y_v, solo_v + dv, m_v, (None,))["ndcg"]
            q = float(qsm_loss_np(solo_v + dv, y_v, m_v, all_v))
            ql = float(qsm_loss_np(solo_v + dv, y_v, m_v, late_v))
            par = 100.0 * dt.std() / max(dv.std(), 1e-8)
            print(f"  [META_V3] {mname:24s} on solo: ALL={nd.mean():.5f} ({nd.mean()-ndcg_by_group(y_v,solo_v,m_v,(None,))['ndcg'].mean():+.5f}) Q={q:.5f} Ql={ql:.5f} dz_sd={dv.std():.4f} par={par:.1f}%", flush=True)

    # Load Tree Sniper v4 deltas (Solo AND PrivShield!)
    s4_dir = SCRATCH / "outputs/tree_sniper_v4_gen10_final_solo"
    s4p_dir = SCRATCH / "outputs/tree_sniper_v4_gen10_final_priv"
    tree_models = {}
    for fam in ("lgb_qsm4", "lgb_et_qsm4", "xgb_qsm4", "cb_qsm4", "tree_qsm4_ens"):
        vp, tp = s4_dir / f"{fam}_val_oof.npy", s4_dir / f"{fam}_test_pred.npy"
        if vp.exists() and tp.exists():
            dv = fc(np.load(vp).astype(np.float64) - solo_v, m_v)
            dt = fc(np.load(tp).astype(np.float64) - solo_t, m_t)
            tree_models[fam] = (dv, dt)
            nd = ndcg_by_group(y_v, solo_v + dv, m_v, (None,))["ndcg"]
            q = float(qsm_loss_np(solo_v + dv, y_v, m_v, all_v))
            ql = float(qsm_loss_np(solo_v + dv, y_v, m_v, late_v))
            par = 100.0 * dt.std() / max(dv.std(), 1e-8)
            print(f"  [TREE_V4_SOLO] {fam:20s} on solo: ALL={nd.mean():.5f} Q={q:.5f} Ql={ql:.5f} dz_sd={dv.std():.4f} par={par:.1f}%", flush=True)

    # Build clean equal-weighted Neural Meta v3 ensemble and Tree Sniper v4 ensembles
    assert meta_models, "No Top-64 Meta v3 models found!"
    meta_v = np.mean([v for v, _ in meta_models.values()], axis=0)
    meta_t = np.mean([t for _, t in meta_models.values()], axis=0)
    tree_v, tree_t = tree_models["tree_qsm4_ens"]
    s4k24_dir = SCRATCH / "outputs/tree_sniper_v4_gen10_final_solo_k24"
    if (s4k24_dir / "tree_qsm4_ens_val_oof.npy").exists():
        tk24_v = fc(np.load(s4k24_dir / "tree_qsm4_ens_val_oof.npy").astype(np.float64) - solo_v, m_v)
        tk24_t = fc(np.load(s4k24_dir / "tree_qsm4_ens_test_pred.npy").astype(np.float64) - solo_t, m_t)
        print(f"  [TREE_V4_K24 ] loaded Top-24 head-focused 4-family ensemble (dz_sd={tk24_v.std():.4f}, par={100*tk24_t.std()/max(tk24_v.std(),1e-8):.1f}%)", flush=True)
        tree_v = 0.55 * tree_v + 0.45 * tk24_v
        tree_t = 0.55 * tree_t + 0.45 * tk24_t
    if (s4p_dir / "tree_qsm4_ens_val_oof.npy").exists():
        treep_v = fc(np.load(s4p_dir / "tree_qsm4_ens_val_oof.npy").astype(np.float64) - priv_v, m_v)
        treep_t = fc(np.load(s4p_dir / "tree_qsm4_ens_test_pred.npy").astype(np.float64) - priv_t, m_t)
        print(f"  [TREE_V4_PRIV] loaded native PrivShield 4-family ensemble (dz_sd={treep_v.std():.4f}, par={100*treep_t.std()/max(treep_v.std(),1e-8):.1f}%)", flush=True)
        if (s4k24_dir / "tree_qsm4_ens_val_oof.npy").exists():
            treep_v = 0.65 * treep_v + 0.35 * tk24_v
            treep_t = 0.65 * treep_t + 0.35 * tk24_t
    else:
        treep_v, treep_t = tree_v, tree_t

    # Strictly ~has_fut-masked BLG24_QSM2 + gentle post-Stage-3 Counter-Physics calibration vector
    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)

    wcp0_v, wcp0_t = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    cp_cal_v = 0.65 * wcp0_v + 0.35 * (v13_v * sc2)
    cp_cal_t = 0.65 * wcp0_t + 0.35 * (v13_t * sc2)

    # Low-DOF, interpretable Stage-3 candidate grid (Solo + Hybrid + PrivShield, all with clean dcp >= 0!)
    # Tuple: (name, base_kind, w_g10, w_m1, w_meta, w_tree, w_blg, w_cp)
    specs = [
        ("S1_PureG10_M09_T04_CP04",    "solo", 1.00, 0.00, 0.90, 0.40, 0.00, 0.04),
        ("S2_PureG10_M10_T05_B10_CP5", "solo", 1.00, 0.00, 1.00, 0.50, 0.10, 0.05),
        ("H1_70G10_30M1_M09_T04_CP04", "solo", 0.70, 0.30, 0.90, 0.40, 0.00, 0.04),
        ("H2_65G10_35M1_M09_T04_B10",  "solo", 0.65, 0.35, 0.90, 0.40, 0.10, 0.00),
        ("H3_65G10_35M1_M09_T04_B10C5","solo", 0.65, 0.35, 0.90, 0.40, 0.10, 0.05),
        ("H4_60G10_40M1_M09_T04_B10C5","solo", 0.60, 0.40, 0.90, 0.40, 0.10, 0.05),
        ("H5_55G10_45M1_M08_T04_B10C5","solo", 0.55, 0.45, 0.80, 0.40, 0.10, 0.05),
        ("H6_75G10_25M1_M10_T04_B10C5","solo", 0.75, 0.25, 1.00, 0.40, 0.10, 0.05),
        ("P1_Priv43_Pure_M09_T04_C04", "priv", 1.00, 0.00, 0.90, 0.40, 0.00, 0.04),
        ("P2_Priv43_Pure_M09_T04_B10C4","priv",1.00, 0.00, 0.90, 0.40, 0.10, 0.04),
        ("P3_Priv43_80P_20M1_M9T4B10C4","priv",0.80, 0.20, 0.90, 0.40, 0.10, 0.04),
    ]

    st_off = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st_off), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st_off)) + mx[st_off]
        pos = np.add.reduceat(y_v, st_off)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st_off) / np.maximum(pos, 1.0), 0.0)

    q1_f = per_feed_qsm(m1_v)
    q53_f = per_feed_qsm(v53)

    print("\n=== FULL 11-GATE GRANDMASTER AUDIT (vs v053d 0.403058 LB AND v060m1 0.403456 LB) ===", flush=True)
    evals = {}
    for nm, kind, wg, wm1, wme, wtr, wbl, wcp in specs:
        bv_ = solo_v if kind == "solo" else priv_v
        bt_ = solo_t if kind == "solo" else priv_t
        tv_use = (0.70 * tree_v + 0.30 * treep_v) if kind == "solo" else treep_v
        tt_use = (0.70 * tree_t + 0.30 * treep_t) if kind == "solo" else treep_t
        sv = fc(wg * bv_ + wm1 * m1_v + wme * meta_v + wtr * tv_use + wbl * blg_v + wcp * cp_cal_v, m_v)
        st = fc(wg * bt_ + wm1 * m1_t + wme * meta_t + wtr * tt_use + wbl * blg_t + wcp * cp_cal_t, m_t)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, all_v))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        hc = hit_at_1(y_v, sv, m_v, all_v)
        da53, se53 = paired(nd - nd53, cluster=cl)
        dam1, sem1 = paired(nd - nd1, cluster=cl)
        dpub_m1 = float((wp / wp.sum() * (nd - nd1)).sum())
        dprv_m1 = float((wr / wr.sum() * (nd - nd1)).sum())
        dl_m1 = float((nd[late_v] - nd1[late_v]).mean())
        fl_m1 = audit_top1_flips_pub(st, m1_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], sv - wcp_v, wcp_v, v53 - ref_wcp_v, ref_wcp_v)
        par = 100.0 * st.std() / max(sv.std(), 1e-8)
        print(
            f"  {nm:28s} | ALL={nd.mean():.5f} (vs53:{da53:+.5f}|vsM1:{dam1:+.5f}±{sem1:.5f}) "
            f"PUBm1={dpub_m1:+.5f} PRVm1={dprv_m1:+.5f} LAm1={dl_m1:+.5f} "
            f"| dQm1={q-q1:+.5f} dQlm1={ql-ql1:+.5f} dH1m1={hc-h1:+.5f} "
            f"| pD3={p3['priv_d3_dNDCG']:+.5f} | df5={fl_m1['df5']:+.4f} dcp={fl_m1['dcp']:+.4f} dfr={fl_m1['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )
        evals[nm] = dict(sv=sv, st=st, nd=nd, qf=per_feed_qsm(sv), q=q, ql=ql, hc=hc, da53=da53, dam1=dam1, dpub_m1=dpub_m1, dprv_m1=dprv_m1, dl_m1=dl_m1, fl=fl_m1, p3=p3, kind=kind)

    # 80-Split Nested Half-Split User-Grouped CV (strictly over Solo candidates!)
    solo_names = [s[0] for s in specs if s[1] == "solo"]
    nd_m1 = np.array([evals[nm]["nd"] - nd1 for nm in solo_names])
    q_m1 = np.array([evals[nm]["qf"] - q1_f for nm in solo_names])
    nd_53 = np.array([evals[nm]["nd"] - nd53 for nm in solo_names])
    q_53 = np.array([evals[nm]["qf"] - q53_f for nm in solo_names])
    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    om1_nd, om1_q, o53_nd, o53_q = [], [], [], []
    wins = {i: 0 for i in range(len(solo_names))}
    for _ in range(40):
        mask_a = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((mask_a, ~mask_a), (~mask_a, mask_a)):
            idx = int(np.argmin(q_m1[:, A_].mean(axis=1)))
            wins[idx] += 1
            om1_nd.append(float(nd_m1[idx, B_].mean()))
            om1_q.append(float(q_m1[idx, B_].mean()))
            o53_nd.append(float(nd_53[idx, B_].mean()))
            o53_q.append(float(q_53[idx, B_].mean()))
    om1_nd, om1_q, o53_nd, o53_q = map(np.array, (om1_nd, om1_q, o53_nd, o53_q))
    best_idx = max(wins, key=wins.get)
    modal_solo = solo_names[best_idx]
    print(
        f"\n=== 80-SPLIT NESTED HALF-SPLIT USER-GROUPED CV (Solo Pool) ===\n"
        f"  vs v053d (0.403058 LB): OOS dNDCG={o53_nd.mean():+.5f} (win={100*(o53_nd>0).mean():.1f}%) | OOS dQSM={o53_q.mean():+.5f} (win={100*(o53_q<0).mean():.1f}%)\n"
        f"  vs v060m1(0.403456 LB): OOS dNDCG={om1_nd.mean():+.5f} (win={100*(om1_nd>0).mean():.1f}%) | OOS dQSM={om1_q.mean():+.5f} (win={100*(om1_q<0).mean():.1f}%)\n"
        f"  Modal QSM winner ({wins[best_idx]}/80): {modal_solo} | wins={ {solo_names[k]: v for k, v in wins.items() if v > 0} }",
        flush=True,
    )

    if not a.write:
        print(f"\n[AUDIT-ONLY DONE in {time.time()-t0:.1f}s] Pass --write --solo-pick <name> --priv-pick <name> to build & validate submissions.", flush=True)
        return

    solo_pick = a.solo_pick or modal_solo
    priv_pick = a.priv_pick or "P2_Priv43_80P_20M1_M08_T4"
    print(f"\n=== BUILDING & OFFICIALLY VALIDATING MORNING SUBMISSIONS ===\n  SOLO: {solo_pick}\n  PRIV: {priv_pick}", flush=True)

    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ctx["pub_f"], m_t)
    h_m = hits_t > 0.5
    n_m = neg_t_eff > 0.5
    mini_ctx = {"A": {"y_v": y_v, "m_t": m_t, "fr_t": A["fr_t"], "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}

    summary = {}
    for label, pick, out_p in [("SOLO", solo_pick, OUT_SOLO), ("PRIVSHIELD", priv_pick, OUT_PRIV)]:
        ev = evals[pick]
        sv, st = ev["sv"], ev["st"]
        test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
        n_over500 = int((test_no_eb > 500.0).sum())
        assert n_over500 == 197, f"[{label}] Expected 197 future hits > 500, got {n_over500}"
        np.save(SCRATCH / f"clean_anchors/val_v060_{label.lower()}_final.npy", sv.astype(np.float32))
        np.save(SCRATCH / f"clean_anchors/test_v060_{label.lower()}_final.npy", st.astype(np.float32))
        np.save(SCRATCH / f"clean_anchors/test_v060_{label.lower()}_no_eb.npy", test_no_eb.astype(np.float32))

        sub_info = build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_no_eb}, out_p, eb_mode="flat_v049")
        key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
        chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        n_h1 = int((chk[h_m] == 1.0).sum())
        n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
        neg_mu = float(chk[n_m].mean())
        print(f"  [{label} OVERRIDE CHECK] hits rank==1.0: {n_h1}/{int(h_m.sum())} (pub: {n_h1_pub}/{int((h_m & pub_r).sum())}) | mean(sc[hits])={chk[h_m].mean():.4f} | mean(sc[neg])={neg_mu:.4f}", flush=True)
        assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08, f"[{label}] Override sanity check FAILED!"

        # Click-redraw SE vs v053d & rank agreement vs v053d/v060m1
        se_info = run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)
        agreements = {}
        for rlab, rsub in [("v053d", V053D_SUB), ("v060m1", V060M1_SUB)]:
            j = pl.read_parquet(out_p).join(pl.read_parquet(rsub), on=["feed_id", "item_id"], suffix="_ref")
            rc = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
            top1 = float(
                j.group_by("feed_id")
                .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
                .select((pl.col("i1") == pl.col("i2")).mean())
                .item()
            )
            agreements[rlab] = dict(rank_corr=rc, top1_agree_pct=100.0 * top1)
            print(f"  [{label}] vs {rlab:8s}: rank_corr={rc:.5f} | top1_agree={100*top1:.2f}%", flush=True)
        sha = sha256_file(out_p)
        print(f"  [{label} READY] {out_p} | size={out_p.stat().st_size/1e6:.2f} MB | sha256={sha}", flush=True)
        summary[label] = dict(pick=pick, path=str(out_p), sha256=sha, ALL=float(ev["nd"].mean()), Q=ev["q"], Ql=ev["ql"], H1=ev["hc"],
                              vs53_ALL=ev["da53"], vsM1_ALL=ev["dam1"], PUBm1=ev["dpub_m1"], PRVm1=ev["dprv_m1"], LAm1=ev["dl_m1"],
                              fl=ev["fl"], p3=ev["p3"], se=se_info, agreements=agreements, sub_info=sub_info)

    (SCRATCH / "clean_anchors/gen10_morning_audit_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n[ALL MORNING SUBMISSIONS VALIDATED & SAVED in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
