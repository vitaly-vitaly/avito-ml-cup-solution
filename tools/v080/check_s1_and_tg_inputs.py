#!/usr/bin/env python3
"""Quick 5s verification of TransGraph v2 inputs, clean_mt18_teacher_fp16, and Stage-1 420+ feature shapes."""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
G16 = Path("/data/avito_v042/global16")
HFEAT = Path("/data/avito_v049_cpu/hfeat")
D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
TG = SCR70 / "transgraph_v1"
CROWD = SCR70 / "crowd_f15_v1"

print("=== 1. TransGraph v2 column & freshness check ===")
for sp, lgp, crp, stp, prp in [
    ("tr292k", TG/"train_292k_lgv3_48.npy", CROWD/"train_292k_crowd8.npy", TG/"train_292k_stic.npy", TG/"train_292k_l6m6_prior.npy"),
    ("val", TG/"val_lgv3_48.npy", CROWD/"val_crowd8.npy", NN/"val/st_ic.npy", TG/"val_sharp_prior.npy"),
    ("test", TG/"test_lgv3_48.npy", CROWD/"test_crowd8.npy", NN/"test/st_ic.npy", TG/"test_sharp_prior.npy"),
]:
    lg = np.load(lgp, mmap_mode="r")
    cr = np.load(crp, mmap_mode="r")
    st = np.load(stp, mmap_mode="r")
    pr = np.load(prp, mmap_mode="r")
    print(f"  {sp:6s}: lg={lg.shape} cr={cr.shape} | lg44_nz={(lg[:,44]>0).mean():.3f} lg45_nz={(lg[:,45]>0).mean():.3f} cr7_nz={(cr[:,7]>0).mean():.3f} | fr_rate={(st==0).mean():.3f} | pr_fr={pr[st==0].mean():.3f} pr_wm={pr[st>0].mean():.3f}")

# Check test_gen10_final_panel col 19
tp = np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy", mmap_mode="r")
vp = np.load(SCR60 / "clean_anchors/val_gen10_final_panel.npy", mmap_mode="r")
wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy")
print(f"  val_panel={vp.shape} test_panel={tp.shape} | max|vp[:,19]-wcp_v|={np.abs(vp[:,19]-wcp_v).max():.6e} | test col19 nz={(np.abs(tp[:,19])>1e-8).mean():.4f}")

print("\n=== 2. clean_mt18_teacher_fp16 & train_292k alignment ===")
t_path = SCR60 / "outputs/clean_mt18_teacher_fp16.npy"
t_arr = np.load(t_path, mmap_mode="r")
tr_m = np.load(NN / "train/m.npy")
print(f"  teacher: shape={t_arr.shape} dtype={t_arr.dtype} | full train rows={int(tr_m.sum()):,} feeds={len(tr_m):,}")
# Check if train_292k feed indices are saved anywhere in TG or D49
print("  TG files:", sorted([p.name for p in TG.iterdir()]))
print("  CROWD files:", sorted([p.name for p in CROWD.iterdir()]))
print("  D49 files:", sorted([p.name for p in D49.iterdir()])[:40])
print("  HFEAT files:", sorted([p.name for p in HFEAT.iterdir()])[:40])
print("  D45 files:", sorted([p.name for p in D45.iterdir()])[:40])
print("  SCR70 dirs:", sorted([p.name for p in SCR70.iterdir()]))
print("  SCR60 dirs:", sorted([p.name for p in SCR60.iterdir()]))
print("  SCR60/outputs:", sorted([p.name for p in (SCR60 / "outputs").iterdir()]))
print("  F32 files:", sorted([p.name for p in F32.iterdir()])[:35])
print("  G16 files:", sorted([p.name for p in G16.iterdir()])[:35])
