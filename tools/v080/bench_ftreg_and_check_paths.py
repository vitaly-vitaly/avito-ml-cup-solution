#!/usr/bin/env python3
"""Quick 20s benchmark: locate exact hivaze_feats path, measure CPU FT_reg speed on saved .pt checkpoints,
and check `e_test - e_val` & `e_test - e_train` embedding drift coverage on TEST!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "24"
os.environ["OPENBLAS_NUM_THREADS"] = "24"
os.environ["MKL_NUM_THREADS"] = "24"

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
D42 = Path("/data/avito_v042")
D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"


def main():
    t0 = time.time()
    # 1. Locate hivaze_feats dir
    hfeat_dir = None
    for cand in (D45 / "hivaze_feats", D49 / "hfeat", D42 / "hivaze_feats", ROOT / "artifacts/hivaze_feats"):
        if (cand / "val/covis3.npy").exists():
            hfeat_dir = cand
            print(f"[FOUND hfeat_dir] {cand}", flush=True)
            break
    if hfeat_dir is None:
        for base in (D45, D49, D42, SCR60, SCR70):
            if base.exists():
                for p in base.rglob("covis3.npy"):
                    print(f"  found covis3.npy at {p}", flush=True)
                    if p.parent.name == "val" and hfeat_dir is None:
                        hfeat_dir = p.parent.parent

    # 2. Check TEST embedding drift coverage (test vs val, test vs train!)
    print(f"\n=== EMBEDDING DRIFT COVERAGE ON TEST ({time.time()-t0:.1f}s) ===", flush=True)
    tiid = np.load(NN / "test/item_id.npy").astype(np.int32)
    teidx = np.load(NN / "test/item_id__embedding_idx.npy").astype(np.int32)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    veidx = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int32)
    vhiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    vheidx = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int32)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    pub_r = np.repeat(tts_f <= np.quantile(tts_f, 0.30), tm)

    u_ti, inv_ti = np.unique(tiid, return_inverse=True)
    # Match test items to val (cand+hist) embeddings
    t_ve = np.full(len(u_ti), -1, dtype=np.int32)
    for arr_i, arr_e in [(viid, veidx), (vhiid, vheidx)]:
        pos = np.searchsorted(u_ti, arr_i)
        ok = (pos < len(u_ti)) & (arr_e >= 0)
        p_ok = pos[ok]; hit = u_ti[p_ok] == arr_i[ok]
        t_ve[p_ok[hit]] = arr_e[ok][hit]

    # Match test items to train candidate+history embeddings (candidates only for speed first)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_eidx = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    t_tre = np.full(len(u_ti), -1, dtype=np.int32)
    for s in range(0, len(tr_iid), 25_000_000):
        ci = np.asarray(tr_iid[s:s + 25_000_000])
        ce = np.asarray(tr_eidx[s:s + 25_000_000])
        pos = np.searchsorted(u_ti, ci)
        ok = (pos < len(u_ti)) & (ce >= 0)
        p_ok = pos[ok]; hit = u_ti[p_ok] == ci[ok]
        t_tre[p_ok[hit]] = ce[ok][hit]

    has_tv_te = (teidx >= 0) & (t_ve[inv_ti] >= 0)
    has_ttr_te = (teidx >= 0) & (t_tre[inv_ti] >= 0)
    has_any_prev = has_tv_te | has_ttr_te
    print(f"  TEST ALL  w/ val_emb={100*has_tv_te.mean():.2f}% | w/ train_emb={100*has_ttr_te.mean():.2f}% | w/ either={100*has_any_prev.mean():.2f}%", flush=True)
    print(f"  TEST PUB  w/ val_emb={100*has_tv_te[pub_r].mean():.2f}% | w/ train_emb={100*has_ttr_te[pub_r].mean():.2f}% | w/ either={100*has_any_prev[pub_r].mean():.2f}%", flush=True)
    print(f"  TEST PRIV w/ val_emb={100*has_tv_te[~pub_r].mean():.2f}% | w/ train_emb={100*has_ttr_te[~pub_r].mean():.2f}% | w/ either={100*has_any_prev[~pub_r].mean():.2f}%", flush=True)

    # 3. CPU FT_reg throughput benchmark on saved checkpoints!
    if hfeat_dir is not None:
        print(f"\n=== CPU FT_reg SPEED BENCHMARK (24 THREADS, {time.time()-t0:.1f}s) ===", flush=True)
        torch.set_num_threads(24)
        sys.path.insert(0, str(SCR60))
        from avito.muon_tabr_ranker import FastSplit, plan_bucket_batches
        from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras
        phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
        vm = np.load(NN / "val/m.npy").astype(np.int32)

        for nm, ck_p in [
            ("MT18 (8.8MB)", D45 / "MT18_edge_g16_pfdclean_s972/last.pt"),
            ("SLATE (35MB)", SCR60 / "outputs/slatepair_v2_g4_e52/best_qsm.pt"),
            ("DCN_E60 (42MB)", SCR60 / "outputs/dcn_v2_g4_e60/best_qsm.pt"),
            ("NI2_E60 (58MB)", SCR60 / "outputs/ni2_full_g4_e60/best_qsm.pt"),
            ("NI2_POP (47MB)", SCR60 / "outputs/gen9_ni2_poplight/best_qsm.pt"),
            ("SIM_E34 (44MB)", SCR60 / "outputs/sim_qsm_g4_e34/best_qsm.pt"),
        ]:
            if not ck_p.exists():
                continue
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            view = ck["cfg"]["view_name"]
            val_sp = FastSplit("val", view, NN, COMP, hfeat_dir, F32, D42 / "global16", torch.device("cpu"))
            model = load_ranker_with_extras(ck, 0, phi_knots, torch.device("cpu"))
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5)
            plan = plan_bucket_batches(val_sp.feed_sizes, np.arange(len(vm)), 4096, 64, True, np.random.default_rng(42))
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
            n_f = sum(len(plan[i]) for i in range(1, 6))
            fps = n_f / dt
            print(f"  [{nm:16s} | view={view:12s}] {fps:6.1f} feeds/s -> 1 fold (3ep)={3*11538/fps/60:5.1f}m | 5 folds={5*3*11538/fps/60:5.1f}m", flush=True)
            del val_sp, model, opt

    # 4. Also inspect neural_meta_v070_v070_solo_k128 filenames
    for d in (SCR70 / "neural_meta_v070_v070_solo_k128", SCR70 / "neural_mlp_v070_v070_solo_k128"):
        if d.exists():
            print(f"  [{d.name}] {[p.name for p in sorted(d.iterdir())]}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
