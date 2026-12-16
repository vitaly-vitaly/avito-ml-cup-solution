#!/usr/bin/env python3
"""2-second diagnostic: check lgv3_48, crowd8, seq_f scales + check saved MT20/MT22/MT5/MT8 .pt checkpoints!"""
from __future__ import annotations
from pathlib import Path
import numpy as np

D45 = Path("/data/avito_v045")
SCR70 = Path(__file__).resolve().parents[2] / "scratch/v070_assets"
TG = SCR70 / "transgraph_v1"

lg = np.load(TG / "val_lgv3_48.npy")
cr = np.load(SCR70 / "crowd_f15_v1/val_crowd8.npy")
z = np.load(TG / "val_seq_active.npz")
sf = z["seq_f"].astype(np.float32)
sc = z["seq_c"]
print(f"lgv3_48: min_col_sd={lg.std(0).min():.5f} max_col_sd={lg.std(0).max():.2f} ratio={lg.std(0).max()/max(lg.std(0).min(),1e-9):.0f}x | finite={np.isfinite(lg).all()}")
print("  top-8 largest std cols:", sorted([(i, float(lg[:,i].std()), float(np.abs(lg[:,i]).max())) for i in range(48)], key=lambda x:-x[1])[:8])
print("  top-8 smallest nz std :", sorted([(i, float(lg[:,i].std()), float(np.abs(lg[:,i]).max())) for i in range(48) if lg[:,i].std()>0], key=lambda x:x[1])[:8])
vld = sc[..., 0] > 0
print(f"seq_f  : finite={np.isfinite(sf[vld]).all()} | col rms={[round(float(np.sqrt((sf[vld][:,j]**2).mean())), 4) for j in range(16)]}")

# Also check which /data/avito_v045 models have saved .pt checkpoints for CPU FT_reg_GOLD6!
print("\n=== ALL .pt checkpoints in /data/avito_v045 ===")
for p in sorted(D45.rglob("*.pt")):
    print(f"  {str(p):90s} {p.stat().st_size/1e6:6.1f} MB")
