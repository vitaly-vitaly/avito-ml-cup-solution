#!/usr/bin/env python3
"""Re-evaluate saved JAX-SlateFormer-v5 FULL checkpoint on FIXED v049 val/test covis3.npy (~20s on TPU!)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v080.gpu.train_jax_slateformer_v5_tpu import (
    FastTpuSplitDatasetV5, init_params, make_eval_step, predict_split_jax,
)

BASE = Path("/content/avito")
CKPT_DIR = BASE / "v80/outputs/jax_sf_v5_full_ndcg15"
NN = BASE / "artifacts/nn"
DATA = BASE / "data/competition"
F32 = BASE / "data_ext/f32"
HFEAT = BASE / "data_ext/hfeat"
G16 = BASE / "data_ext/global16"

for sp in ("train", "val", "test"):
    c = np.load(HFEAT / sp / "covis3.npy", mmap_mode="r")
    s = np.asarray(c[::50], dtype=np.float32)
    print(f"[CHECK {sp:5s}/covis3.npy] shape={c.shape} dtype={c.dtype} means={s.mean(0)} stds={s.std(0)}", flush=True)

phi_knots = jnp.asarray(np.load(BASE / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32))
va = FastTpuSplitDatasetV5("val", "full_g16", NN, DATA, F32, HFEAT, G16, preload_emb=True)
te = FastTpuSplitDatasetV5("test", "full_g16", NN, DATA, F32, HFEAT, G16, preload_emb=True)
va_y = np.load(NN / "val/target.npy").astype(np.float32)
va_sic = np.load(NN / "val/st_ic.npy").astype(np.float32)
va_cold_f = np.add.reduceat((va_sic == 0).astype(np.float32), va.co[:-1]) / va.m >= 0.5
_, _, late_v = val_splits(str(NN))

st = np.load(CKPT_DIR / "dense_stats.npz")
dense_mu = jnp.asarray(st["mu"].astype(np.float32))
dense_sd = jnp.asarray(st["sd"].astype(np.float32))
p0 = init_params(jax.random.PRNGKey(0), va.n_dense, d=384, n_heads=8, n_hist_layers=2, n_cand_layers=4)
_, treedef = jax.tree_util.tree_flatten(p0)
w = np.load(CKPT_DIR / "best_ema_weights.npz")
ema_params = jax.tree.unflatten(treedef, [jnp.asarray(w[f"p{i}"], dtype=jnp.float32) for i in range(len(w.files))])

eval_step = make_eval_step(phi_knots, dense_mu, dense_sd, True, 8)
t0 = time.time()
vp = predict_split_jax(eval_step, ema_params, va)
tp = predict_split_jax(eval_step, ema_params, te)
nd = ndcg_by_group(va_y, vp, va.m, (None,))["ndcg"]
qa = float(qsm_loss_np(vp, va_y, va.m, va.m > 0))
ql = float(qsm_loss_np(vp, va_y, va.m, late_v))
print(f"\n[FIXED JAX-SF-v5 FULL in {time.time()-t0:.1f}s] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} COLD50={nd[va_cold_f].mean():.5f} | Q={qa:.5f} Ql={ql:.5f} | par={100*tp.std()/vp.std():.1f}%", flush=True)
np.save(CKPT_DIR / "val_pred_fixed.npy", vp.astype(np.float32))
np.save(CKPT_DIR / "test_pred_fixed.npy", tp.astype(np.float32))
(CKPT_DIR / "metrics_fixed.json").write_text(json.dumps({"ALL": float(nd.mean()), "LA": float(nd[late_v].mean()), "COLD50": float(nd[va_cold_f].mean()), "Q": qa, "Ql": ql}, indent=2))
