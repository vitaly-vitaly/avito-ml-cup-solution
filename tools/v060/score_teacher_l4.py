#!/usr/bin/env python3
"""L4-RAM-Safe Clean Teacher Scorer on ALL 3.15M train feeds (MmapFastSplit storage=cpu).

Fixes OOM on 23 GB L4 by keeping train split in COW-mmap host RAM (~27 GB << 52 GiB)
and streaming mini-batches to L4 GPU. Implements exact P0.8 domain_mix(p_rand) + tf32=False
+ val QSM scalar temperature calibration!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, "/content/avito")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import FastSplit, MuonTabRRanker, predict_split
from mmap_fast_split import MmapFastSplit
from train_lupi_v2_gpu import load_any_ranker


def center_per_feed(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(sc.astype(np.float64), st) / m, m)
    return (sc - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=ckpt_path=weight")
    ap.add_argument("--out", type=Path, default=Path("/content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/avito/hivaze_feats/clean_teacher_members"))
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--prand", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    m_tr = np.load(a.nn_dir / "train/m.npy")
    m_va = np.load(a.nn_dir / "val/m.npy")
    y_va = np.load(a.nn_dir / "val/target.npy")
    f32 = a.f32_dir if a.f32_dir.exists() else None

    p_rand = np.nan_to_num(np.load(a.prand).astype(np.float32), nan=0.0)
    p_rand[m_tr < 50] = 0.0

    parsed = []
    by_view: dict[str, list[tuple[str, Path, float, dict]]] = {}
    for item in a.ckpts:
        nm, p_s, w_s = item.split("=")
        parsed.append((nm, Path(p_s), float(w_s)))
        tr_p = a.cache_dir / f"{nm}_tr_fp16.npy"
        va_p = a.cache_dir / f"{nm}_va_f32.npy"
        if tr_p.exists() and va_p.exists():
            print(f"[teacher cache hit] {nm}", flush=True)
            continue
        ck = torch.load(Path(p_s), map_location="cpu", weights_only=False)
        by_view.setdefault(ck["cfg"]["view_name"], []).append((nm, Path(p_s), float(w_s), ck))

    for view_name, items in by_view.items():
        t_ld = time.time()
        g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None
        val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
        tr = MmapFastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
        tr.set_domain_mix(p_rand)
        print(f"[teacher load] {view_name} in {time.time()-t_ld:.1f}s (MmapFastSplit cpu, p_rand mix, tf32=False)", flush=True)
        for nm, _, _, ck in items:
            t1 = time.time()
            mod = load_any_ranker(ck, phi_knots, dev).eval()
            mod.use_validation_domain()
            sc_v = center_per_feed(predict_split(mod, val, max_cand=24576), m_va)
            sc_t = center_per_feed(predict_split(mod, tr, max_cand=24576), m_tr)
            np.save(a.cache_dir / f"{nm}_va_f32.npy", sc_v.astype(np.float32))
            np.save(a.cache_dir / f"{nm}_tr_fp16.npy", sc_t.astype(np.float16))
            nd = ndcg_by_group(y_va, sc_v, m_va, (None,))["ndcg"].mean()
            print(f"  [score] {nm:16s} | val={nd:.5f} sd_v={sc_v.std():.4f} sd_tr={sc_t.std():.4f} ({(time.time()-t1)/60:.1f}m)", flush=True)
            del mod, sc_v, sc_t
            torch.cuda.empty_cache()
        del tr, val
        torch.cuda.empty_cache()

    w_sum = sum(w for _, _, w in parsed)
    acc_tr = np.zeros(int(m_tr.sum()), dtype=np.float32)
    acc_va = np.zeros(int(m_va.sum()), dtype=np.float32)
    for nm, _, w in parsed:
        va_arr = np.load(a.cache_dir / f"{nm}_va_f32.npy").astype(np.float32)
        tr_arr = np.load(a.cache_dir / f"{nm}_tr_fp16.npy").astype(np.float32)
        sd = float(va_arr.std()) + 1e-6
        acc_va += (w / w_sum) * (va_arr / sd)
        acc_tr += (w / w_sum) * (tr_arr / sd)
        del va_arr, tr_arr
    acc_va = center_per_feed(acc_va, m_va)
    acc_tr = center_per_feed(acc_tr, m_tr)
    res = minimize(lambda x: qsm_loss_np(x[0] * acc_va, y_va, m_va, m_va > 0), [1.15], method="Nelder-Mead")
    temp = float(res.x[0])
    acc_va *= temp; acc_tr *= temp
    nd_v = ndcg_by_group(y_va, acc_va, m_va, (None,))["ndcg"].mean()
    q_v = qsm_loss_np(acc_va, y_va, m_va, m_va > 0)
    np.save(a.out, acc_tr.astype(np.float16))
    print(f"[TEACHER DONE] val={nd_v:.5f} Q={q_v:.5f} temp={temp:.3f} -> {a.out} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
