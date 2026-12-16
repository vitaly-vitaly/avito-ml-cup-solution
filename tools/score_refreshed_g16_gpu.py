"""Chronological Val-Late Proof & Test Scoring for Val-Refreshed g16 on MT5 / MT12 checkpoints!

Loads a trained MuonTabR checkpoint (e.g. MT5_full_g16_knots or MT12_full_luo_g16_pre2) and evaluates:
  1. Original val_g16 vs Refreshed val_g16 (updated strictly with val fit+tune) on val_late (Sep 23)!
     Prints exact val_late NDCG & QSM delta so we only promote test_g16_refreshed if chronological proof wins!
  2. Saves val_scores_g16ref.npy & test_scores_g16ref.npy cleanly to --out-dir!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import FastSplit, MuonTabRRanker, predict_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--orig-g16", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--ref-g16", type=Path, default=Path("/workspace/avito/global16_refreshed"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    model = MuonTabRRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    view = ck["cfg"]["view_name"]
    f32 = a.f32_dir if a.f32_dir.exists() else None

    _, _, late_v = val_splits(str(a.nn_dir))
    va_orig = FastSplit("val", view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, a.orig_g16, dev, storage="gpu")
    sc_orig = predict_split(model, va_orig)
    del va_orig
    va_ref = FastSplit("val", view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, a.ref_g16, dev, storage="gpu")
    sc_ref = predict_split(model, va_ref)

    nd0 = ndcg_by_group(va_ref.targets, sc_orig, va_ref.feed_sizes, (None,))["ndcg"]
    nd1 = ndcg_by_group(va_ref.targets, sc_ref, va_ref.feed_sizes, (None,))["ndcg"]
    q0 = qsm_loss_np(sc_orig, va_ref.targets, va_ref.feed_sizes, late_v)
    q1 = qsm_loss_np(sc_ref, va_ref.targets, va_ref.feed_sizes, late_v)
    print(
        f"[{a.ckpt.parent.name}] Chronological val_late g16 refresh: "
        f"NDCG {nd0[late_v].mean():.6f} -> {nd1[late_v].mean():.6f} (d={nd1[late_v].mean()-nd0[late_v].mean():+.6f}) | "
        f"QSM {q0:.5f} -> {q1:.5f} (d={q1-q0:+.5f})",
        flush=True,
    )
    del va_ref
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    te_ref = FastSplit("test", view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, a.ref_g16, dev, storage="gpu")
    sc_te = predict_split(model, te_ref)
    np.save(a.out_dir / "val_scores_g16ref.npy", sc_ref)
    np.save(a.out_dir / "test_scores_g16ref.npy", sc_te)
    print(f"Saved refreshed val/test scores to {a.out_dir} | std v/t={sc_ref.std():.3f}/{sc_te.std():.3f}", flush=True)


if __name__ == "__main__":
    main()
