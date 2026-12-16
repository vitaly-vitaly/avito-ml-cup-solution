#!/usr/bin/env python3
"""3-second root-cause diagnosis: why did `tgv22_exactnull_s42` get CLONE dQ=-0.00633 yet VAL has_ff dQ=+0.00082?!
Checks: (1) mean/std of lgv3_48 & seq_f on tr292k vs val vs test, (2) scale/distribution of `prior` on tr292k vs val,
(3) correlation of `tgv22` with `wcp60`, `v17`, `prior`, `f5`, `df5` on CLONE vs VAL!"""
from __future__ import annotations
from pathlib import Path
import numpy as np

SCR60 = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
SCR70 = Path(__file__).resolve().parents[2] / "scratch/v070_assets"
OUT80 = Path(__file__).resolve().parents[2] / "scratch/v080"
TG = SCR70 / "transgraph_v1"

lg_tr = np.load(TG / "train_292k_lgv3_48.npy", mmap_mode="r")
lg_v = np.load(TG / "val_lgv3_48.npy")
lg_t = np.load(TG / "test_lgv3_48.npy")
pr_tr = np.load(TG / "train_292k_l6m6_prior.npy", mmap_mode="r")
pr_v = np.load(TG / "val_sharp_prior.npy")
wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy")
v17 = np.load(SCR70 / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy")
tg_v = np.load(OUT80 / "tgv22_exactnull_s42/val_tgv2.npy")
tg_c = np.load(OUT80 / "tgv22_exactnull_s42/clone48k_tgv2.npy")

ws = np.load(TG / "train_292k_win_shard.npy")
m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
ho_r = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])

lg_ho = np.asarray(lg_tr[ho_r])
pr_ho = np.asarray(pr_tr[ho_r])
hf_ho = lg_ho[:, 44] > 0.5
hf_v = lg_v[:, 44] > 0.5
hf_t = lg_t[:, 44] > 0.5

print(f"PRIOR stats: CLONE mean={pr_ho.mean():+.4f} sd={pr_ho.std():.4f} | VAL mean={pr_v.mean():+.4f} sd={pr_v.std():.4f}")
print(f"has_ff rate: CLONE={100*hf_ho.mean():.2f}% | VAL={100*hf_v.mean():.2f}% | TEST={100*hf_t.mean():.2f}%")
print(f"TGv22 on has_ff: CLONE mean={tg_c[hf_ho].mean():+.4f} sd={tg_c[hf_ho].std():.4f} | VAL mean={tg_v[hf_v].mean():+.4f} sd={tg_v[hf_v].std():.4f}")
print(f"TGv22 on ~has_ff: CLONE mean={tg_c[~hf_ho].mean():+.4f} sd={tg_c[~hf_ho].std():.4f} | VAL mean={tg_v[~hf_v].mean():+.4f} sd={tg_v[~hf_v].std():.4f}")
print(f"CORRS on VAL has_ff: corr(tg, wcp60)={np.corrcoef(tg_v[hf_v], wcp[hf_v])[0,1]:+.4f} | "
      f"corr(tg, v17)={np.corrcoef(tg_v[hf_v], v17[hf_v])[0,1]:+.4f} | "
      f"corr(wcp60, v17)={np.corrcoef(wcp[hf_v], v17[hf_v])[0,1]:+.4f} | "
      f"corr(tg, pr_v)={np.corrcoef(tg_v[hf_v], pr_v[hf_v])[0,1]:+.4f} | "
      f"corr(tg, lg_df5_col1)={np.corrcoef(tg_v[hf_v], lg_v[hf_v, 1])[0,1]:+.4f}")
print(f"CORRS on CLONE has_ff: corr(tg, pr_ho)={np.corrcoef(tg_c[hf_ho], pr_ho[hf_ho])[0,1]:+.4f} | "
      f"corr(tg, lg_df5_col1)={np.corrcoef(tg_c[hf_ho], lg_ho[hf_ho, 1])[0,1]:+.4f}")

# Check EVERY col of lgv3_48 where CLONE vs VAL active mean/std differs by > 2x!
print("\nlgv3_48 col drift (CLONE vs VAL vs TEST on active has_ff rows):")
for j in range(48):
    sc = float(lg_ho[hf_ho, j].std()); sv = float(lg_v[hf_v, j].std()); st = float(lg_t[hf_t, j].std())
    mc = float(lg_ho[hf_ho, j].mean()); mv = float(lg_v[hf_v, j].mean()); mt = float(lg_t[hf_t, j].mean())
    ratio = sv / max(sc, 1e-6)
    if ratio > 1.8 or ratio < 0.55 or abs(mv - mc) > 0.5 * max(sc, 1e-4):
        print(f"  col {j:2d}: CLONE mu={mc:+.4f} sd={sc:.4f} | VAL mu={mv:+.4f} sd={sv:.4f} (r={ratio:.2f}) | TEST mu={mt:+.4f} sd={st:.4f}")

# Check seq_f col drift (CLONE vs VAL)!
z_tr = np.load(TG / "train_292k_seq_active.npz"); z_v = np.load(TG / "val_seq_active.npz")
sf_tr = z_tr["seq_f"][:100000].astype(np.float32); sc_tr = z_tr["seq_c"][:100000]
sf_v = z_v["seq_f"].astype(np.float32); sc_v = z_v["seq_c"]
vm_tr = sc_tr[..., 0] > 0; vm_v = sc_v[..., 0] > 0
print("\nseq_f col drift (TR vs VAL on valid events):")
for j in range(16):
    st_r = float(sf_tr[vm_tr, j].std()); sv_r = float(sf_v[vm_v, j].std())
    mt_r = float(sf_tr[vm_tr, j].mean()); mv_r = float(sf_v[vm_v, j].mean())
    if sv_r / max(st_r, 1e-6) > 1.5 or sv_r / max(st_r, 1e-6) < 0.65 or abs(mv_r - mt_r) > 0.4 * max(st_r, 1e-4):
        print(f"  seq col {j:2d}: TR mu={mt_r:+.4f} sd={st_r:.4f} | VAL mu={mv_r:+.4f} sd={sv_r:.4f} (r={sv_r/max(st_r,1e-6):.2f})")
