#!/usr/bin/env python3
"""Inspect raw columns in artifacts/nn/{train,val,test}, global16/feature_names.json, and behav_metric assets."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / "artifacts/nn"
G16 = Path("/data/avito_v042/global16")
SCR60 = ROOT / "scratch/gpu_v060"

print("=== 1. artifacts/nn/val files ===")
for p in sorted((NN / "val").iterdir()):
    if p.suffix == ".npy":
        a = np.load(p, mmap_mode="r")
        print(f"  {p.name:36s}: shape={str(a.shape):16s} dtype={a.dtype}")
    else:
        print(f"  {p.name}")

print("\n=== 2. artifacts/nn/train extra files ===")
vnames = {p.name for p in (NN / "val").iterdir()}
for p in sorted((NN / "train").iterdir()):
    if p.name not in vnames:
        print(f"  {p.name}")
print(f"  train history__item_id len = {len(np.load(NN/'train/history__item_id.npy', mmap_mode='r')):,}")
print(f"  val   history__item_id len = {len(np.load(NN/'val/history__item_id.npy', mmap_mode='r')):,}")
print(f"  test  history__item_id len = {len(np.load(NN/'test/history__item_id.npy', mmap_mode='r')):,}")

print("\n=== 3. global16/feature_names.json ===")
print((G16 / "feature_names.json").read_text())

print("\n=== 4. behav_metric & v060_feats_fp16 ===")
print("  behav_metric:", sorted([p.name for p in (SCR60 / "outputs/behav_metric").iterdir()]))
print("  v060_feats_fp16:", sorted([p.name for p in (SCR60 / "v060_feats_fp16").iterdir()]))
print("  r7_v060_feats:", sorted([p.name for p in (SCR60 / "r7_v060_feats").iterdir()]))

print("\n=== 5. data/competition/val files ===")
for p in sorted((ROOT / "data/competition/val").iterdir()):
    print(f"  {p.name}")
