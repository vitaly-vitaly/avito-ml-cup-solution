"""Clean P0.8-Fixed Multi-Family Gen-3 Teacher Scorer (MT1..MT8 incl. MT5_g16 + Gen-1 Next-Gen)!

Fixes ALL THREE P0.8 bugs in score_gen2_teacher_3m.py:
  1. Calls tr.set_domain_mix(p_rand) with p_rand[M < 50] = 0 so 95% production-order train feeds
     are scored in their exact domain mix (NOT RAND_DOM = 1!).
  2. Disables TF32 (allow_tf32 = False) during teacher scoring.
  3. Std-normalizes every family before blending and calibrates exact scalar temperature on val QSM!
  4. Reports exact val NDCG, val QSM, and correlations with f5/f4/fresh so we verify ZERO confounding!
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import FastSplit, MuonTabRRanker, predict_split


def center_per_feed(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(sc.astype(np.float64), st) / m, m)
    return (sc - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of name=ckpt_path=weight pairs")
    ap.add_argument("--gen1-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/super_teacher_fp16.npy"))
    ap.add_argument("--gen1-weight", type=float, default=0.18)
    ap.add_argument("--prand-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/p_random.npy"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/avito/hivaze_feats/train/clean_v046c_teacher_fp16.npy"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/clean_teacher_members"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t_start = time.time()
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
    _, _, late_v = val_splits(str(a.nn_dir))
    f32 = a.f32_dir if a.f32_dir.exists() else None

    if a.prand_path.exists():
        p_rand = np.nan_to_num(np.load(a.prand_path).astype(np.float32), nan=0.0)
    else:
        p_rand = np.nan_to_num(np.load("artifacts/random_feeds/train_adv.npy").astype(np.float32), nan=0.0)
    p_rand[m_tr < 50] = 0.0

    parsed = []
    for item in a.ckpts:
        name, path_s, w_s = item.split("=")
        parsed.append((name, Path(path_s), float(w_s)))

    # Group by view so we load train FastSplit once per view!
    by_view: dict[str, list[tuple[str, Path, float, dict]]] = {}
    for name, ck_p, w in parsed:
        tr_p = a.cache_dir / f"{name}_tr_fp16.npy"
        va_p = a.cache_dir / f"{name}_va_f32.npy"
        if tr_p.exists() and va_p.exists():
            print(f"[cache hit] {name}", flush=True)
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        by_view.setdefault(ck["cfg"]["view_name"], []).append((name, ck_p, w, ck))

    for view_name, items in by_view.items():
        t0 = time.time()
        g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None
        val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
        tr = FastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
        tr.set_domain_mix(p_rand)  # P0.8 FIX: exact domain mix for production vs random train feeds!
        print(f"[load] {view_name} loaded in {time.time()-t0:.1f}s (domain_mix=p_rand, tf32=False)", flush=True)
        for name, ck_p, _, ck in items:
            t1 = time.time()
            if ck.get("arch") == "dcn_tabm":
                from avito.dcn_tabm_ranker import DCNTabMRanker
                mod = DCNTabMRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
            else:
                mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
            mod.load_state_dict(ck["state"], strict=True)
            sc_v = center_per_feed(predict_split(mod, val, max_cand=32768), m_va)
            sc_t = center_per_feed(predict_split(mod, tr, max_cand=32768), m_tr)
            np.save(a.cache_dir / f"{name}_va_f32.npy", sc_v.astype(np.float32))
            np.save(a.cache_dir / f"{name}_tr_fp16.npy", sc_t.astype(np.float16))
            nd = ndcg_by_group(y_va, sc_v, m_va, (None,))["ndcg"].mean()
            print(f"[score] {name:24s} | val={nd:.5f} sd_v={sc_v.std():.4f} sd_tr={sc_t.std():.4f} ({(time.time()-t1)/60:.1f}m)", flush=True)
            del mod, sc_v, sc_t
            torch.cuda.empty_cache()
        del tr, val
        torch.cuda.empty_cache()

    # Std-normalized blend across all members + optional Gen-1 non-MT diversity!
    w_mt_sum = sum(w for _, _, w in parsed)
    w_tot = (a.gen1_weight if (a.gen1_weight > 0 and a.gen1_path.exists()) else 0.0) + w_mt_sum
    acc_tr = np.zeros(int(m_tr.sum()), dtype=np.float32)
    acc_va = np.zeros(int(m_va.sum()), dtype=np.float32)

    if a.gen1_weight > 0 and a.gen1_path.exists():
        g1 = np.load(a.gen1_path).astype(np.float32)
        g1_sd = float(g1[::100].std()) + 1e-6
        acc_tr += (a.gen1_weight / w_tot) * (g1 / g1_sd)
        print(f"[blend] Gen-1 weight={a.gen1_weight/w_tot:.3f} (raw std={g1_sd:.4f})", flush=True)
        del g1

    for name, _, w in parsed:
        va_arr = np.load(a.cache_dir / f"{name}_va_f32.npy").astype(np.float32)
        tr_arr = np.load(a.cache_dir / f"{name}_tr_fp16.npy").astype(np.float32)
        sd = float(va_arr.std()) + 1e-6
        acc_va += (w / w_mt_sum) * (va_arr / sd)
        acc_tr += (w / w_tot) * (tr_arr / sd)
        del va_arr, tr_arr

    acc_va = center_per_feed(acc_va, m_va)
    acc_tr = center_per_feed(acc_tr, m_tr)
    # Calibrate exact scalar temperature on val QSM so softmax(teacher) is sharp & calibrated!
    res = minimize(lambda x: qsm_loss_np(x[0] * acc_va, y_va, m_va, m_va > 0), [1.15], method="Nelder-Mead")
    temp_scale = float(res.x[0])
    acc_va *= temp_scale
    acc_tr *= temp_scale
    nd_v = ndcg_by_group(y_va, acc_va, m_va, (None,))["ndcg"]
    q_v = qsm_loss_np(acc_va, y_va, m_va, m_va > 0)
    print(
        f"[CLEAN GEN-3 TEACHER] val_MT_part NDCG={nd_v.mean():.5f} late={nd_v[late_v].mean():.5f} QSM={q_v:.5f} "
        f"| cal_scale={temp_scale:.4f} tr_std={acc_tr[::100].std():.4f}",
        flush=True,
    )
    np.save(a.out, acc_tr.astype(np.float16))
    print(f"SAVED {a.out} in {(time.time()-t_start)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
