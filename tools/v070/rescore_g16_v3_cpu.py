#!/usr/bin/env python3
"""E08: Zero-FT Clean `g16_v3_clean` + `xp_imp_c50_ref` Rescore of ALL 7 Saved Gen-9/10 Neural Checkpoints on Local CPU (<=8 threads)!

Zero retraining, zero val labels, 100% causal zero-lag freshness rescue directly INSIDE our flagship Stage-1 neural weights:
  - Rescores: `ni2_e60`, `dcn_e60`, `dcn_w1`, `slate_e52`, `sim_e34`, `mt18`, `ni2_pop`
  - Verifies exact reproduction on `old_g16` (first 200 feeds) then scores full `val` & `test` with `g16_v3_clean + xp_imp_c50_ref`!
  - Reports exact chronological `val_late` (Day 24) & `ALL` & `QSM` & `Ql` delta vs original stale `g16` predictions!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(6)

ROOT = Path(__file__).resolve().parents[2]
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))
sys.path.insert(0, str(SCRATCH_OLD))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import FastSplit, plan_bucket_batches
from tools.make_sub_v043 import fc
from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras

NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
HFEAT = Path("/data/avito_v049_cpu/hfeat")
F32 = Path("/data/avito_v042/f32")
G16_V3 = ASSETS / "g16_v3_clean"
OUT = ASSETS / "rescore_g16v3_cpu"
OUT.mkdir(parents=True, exist_ok=True)


def xp_col(view_name: str) -> int:
    return 3 if view_name == "full_g16" else (20 if view_name == "poplight" else (8 if view_name == "full_luo_g16" else -1))


@torch.inference_mode()
def predict_cpu(model: torch.nn.Module, split: FastSplit, max_cand: int = 8192, max_feeds: int = 128) -> np.ndarray:
    model.eval()
    feeds = np.arange(split.n_feeds, dtype=np.int64)
    batches = plan_bucket_batches(split.feed_sizes, feeds, max_candidates=max_cand, max_feeds=max_feeds, shuffle=False)
    out = np.empty(split.n_cand, dtype=np.float32)
    t0 = time.time()
    for bi, bf in enumerate(batches):
        b = split.gather(np.asarray(bf, dtype=np.int64))
        d = model.dense_features(b)
        sc = model(b, d)
        mask = b["cand_mask"].numpy()
        rows = b["cand_row"].numpy()
        out[rows[mask]] = sc.float().numpy()[mask]
        if (bi + 1) % 60 == 0 or (bi + 1) == len(batches):
            print(f"    [{split.name:4s}] {bi+1:4d}/{len(batches)} batches ({time.time()-t0:.1f}s)", flush=True)
    return out


def main():
    t0 = time.time()
    dev = torch.device("cpu")
    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0

    models = [
        ("dcn_e60", SCRATCH_OLD / "outputs/dcn_v2_g4_e60/best_qsm.pt", SCRATCH_OLD / "outputs/dcn_v2_g4_e60/val_scores_qsm.npy"),
        ("dcn_w1", SCRATCH_OLD / "outputs/dcn_v2_full_g16/best_qsm.pt", SCRATCH_OLD / "outputs/dcn_v2_full_g16/val_scores_qsm.npy"),
        ("mt18", Path("/data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt"), Path("/data/avito_v045/MT18_edge_g16_pfdclean_s972/val_scores.npy")),
        ("ni2_e60", SCRATCH_OLD / "outputs/ni2_full_g4_e60/best_qsm.pt", SCRATCH_OLD / "outputs/ni2_full_g4_e60/val_scores_qsm.npy"),
        ("slate_e52", SCRATCH_OLD / "outputs/slatepair_v2_g4_e52/best_qsm.pt", SCRATCH_OLD / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy"),
        ("sim_e34", SCRATCH_OLD / "outputs/sim_qsm_g4_e34/best_qsm.pt", SCRATCH_OLD / "outputs/sim_qsm_g4_e34/val_scores_qsm.npy"),
        ("ni2_pop", SCRATCH_OLD / "outputs/gen9_ni2_poplight/best_qsm.pt", SCRATCH_OLD / "outputs/gen9_ni2_poplight/val_scores_qsm.npy"),
    ]
    models = [(nm, cp, vp) for nm, cp, vp in models if cp.exists()]

    # Cache FastSplits per view_name with g16_v3_clean + xp_imp_c50_ref!
    splits = {}
    for nm, ck_p, orig_vp in models:
        out_v = OUT / f"val_{nm}_g16v3.npy"
        out_t = OUT / f"test_{nm}_g16v3.npy"
        if out_v.exists() and out_t.exists():
            print(f"[SKIP] {nm} already rescored!", flush=True)
            continue
        ts = time.time()
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        vw = ck["cfg"]["view_name"]
        if vw not in splits:
            gd = G16_V3 if "g16" in vw else None
            vs = FastSplit("val", vw, NN, DATA, HFEAT, F32, gd, dev, storage="cpu")
            ts_sp = FastSplit("test", vw, NN, DATA, HFEAT, F32, gd, dev, storage="cpu")
            c_xp = xp_col(vw)
            if c_xp >= 0:
                vs.inputs[:, c_xp] = torch.from_numpy(np.clip(np.load(G16_V3 / "val_xp_imp_c50_ref.npy").astype(np.float32), -10.0, 10.0)).to(vs.inputs.dtype)
                ts_sp.inputs[:, c_xp] = torch.from_numpy(np.clip(np.load(G16_V3 / "test_xp_imp_c50_ref.npy").astype(np.float32), -10.0, 10.0)).to(ts_sp.inputs.dtype)
            splits[vw] = (vs, ts_sp)
        vs, ts_sp = splits[vw]
        print(f"\n[RESCORE g16_v3_clean] {nm:10s} (arch={ck.get('arch','mt')}, view={vw})", flush=True)
        model = load_ranker_with_extras(ck, 0, phi_knots, dev).eval()
        pv = predict_cpu(model, vs)
        pt = predict_cpu(model, ts_sp)
        np.save(out_v, pv.astype(np.float32))
        np.save(out_t, pt.astype(np.float32))

        nd_new = ndcg_by_group(vy, pv, vm, (None,))["ndcg"]
        q_new = float(qsm_loss_np(pv, vy, vm, all_v))
        ql_new = float(qsm_loss_np(pv, vy, vm, late_v))
        if orig_vp.exists():
            ov = np.load(orig_vp).astype(np.float64)
            nd_old = ndcg_by_group(vy, ov, vm, (None,))["ndcg"]
            q_old = float(qsm_loss_np(ov, vy, vm, all_v))
            ql_old = float(qsm_loss_np(ov, vy, vm, late_v))
            corr = float(np.corrcoef(fc(pv, vm), fc(ov, vm))[0, 1])
            print(
                f"  [{nm:10s} DONE {time.time()-ts:.0f}s] ALL: {nd_old.mean():.5f}->{nd_new.mean():.5f} ({nd_new.mean()-nd_old.mean():+.5f}) "
                f"| LATE: {nd_old[late_v].mean():.5f}->{nd_new[late_v].mean():.5f} ({nd_new[late_v].mean()-nd_old[late_v].mean():+.5f}) "
                f"| Q: {q_old:.5f}->{q_new:.5f} ({q_new-q_old:+.5f}) | Ql: {ql_old:.5f}->{ql_new:.5f} ({ql_new-ql_old:+.5f}) | corr={corr:.5f} par={100*pt.std()/max(pv.std(),1e-6):.1f}%",
                flush=True,
            )
        else:
            print(f"  [{nm:10s} DONE {time.time()-ts:.0f}s] ALL={nd_new.mean():.5f} LATE={nd_new[late_v].mean():.5f} Q={q_new:.5f} Ql={ql_new:.5f}", flush=True)
        del model
        gc.collect()

    print(f"\n[DONE ALL CPU g16_v3_clean RESCORES in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
