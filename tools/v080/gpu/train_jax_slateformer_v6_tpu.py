#!/usr/bin/env python3
"""v080 COLAB TPU V5E1 GEN-12 BREAKTHROUGH: `JAX-SlateFormer-v6`
  (Full K=256 Hist + 2x Interleaved C2H/C2C + Separate Prod-Order `pos` Aux Head + Optional Clean Super-Teacher KD + Fast Full-Train Scoring!)

Directly fixes EVERY gap between `v5` (plateau 0.385) and `MT24` (plateau 0.394+):
  1. SEPARATE PRODUCTION-ORDER AUX HEAD (`pos_head`): `softmax(-pos / 10.0)` weighted by `(1 - p_random)`,
     annealed `pw = 0.50 -> 0.10`! Injects 100x denser noiseless listwise representation supervision across all
     246.7M train rows while keeping the main TabM-K8 click head 100% DEBIASED Pure `Scroll-MLE v2`!
  2. FULL `K=256` HISTORY (`70.4%` of val/test feeds have `128 < H <= 256`!) + 2x INTERLEAVED C2H Cross-Attention
     (C2H #1 -> first half C2C -> C2H #2 -> second half C2C!) so candidates refine queries from slate context
     before re-attending to all 256 history events!
  3. UNIFIED ROUND-1 & ROUND-2 LOSS:
       - Round-1 (`--teacher-w 0.0`): 100% Pure `Scroll-MLE v2` (`alpha=0.85 * beta_mle[pos]`) + `pos_aux` (+ optional `lambda_w` SoftLambdaNDCG).
       - Round-2 (`--teacher-path ... --teacher-w 0.40`): Debiased Clean Super-Teacher KD strictly in debiased logit space
         (`KL(softmax(teacher / T) || softmax(student / T)) * T^2`, ZERO scroll-bias contamination!) + Scroll-MLE hard clicks + `pos_aux`!
  4. ZERO EVAL TRUNCATION (`EVAL_BUCKETS` up to `320` > `max(val/test m) = 300`, `K=256`) + gentler `--st-drop-p 0.08`.
  5. FAST TPU FULL-TRAIN INFERENCE (`--predict-train-out` or `--eval-only-ckpt`): scores all 246.7M train rows in ~8-10 min
     to build our 4-Paradigm Gen-12 Clean Super-Teacher!
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group

PADDING_LOGIT = -1e4
N_CATS = 60
N_EV_TYPES = 16
N_EV_SRCS = 40
MAX_HIST = 256
GRAD_ACCUM = 4
CTX20_SLICE = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], dtype=np.int32)

TRAIN_BUCKETS = [
    (64,  64, 128),
    (160, 24, 256),
    (320, 12, 256),
]
EVAL_BUCKETS = [
    (64,  64, 256),
    (160, 24, 256),
    (320, 12, 256),
]


def _pick_hfeat(hd: Path, stem: str) -> Path:
    for nm in (f"{stem}.npy", f"{stem}_f32.npy"):
        p = hd / nm
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing {stem}(_f32).npy in {hd}")


class FastTpuSplitDatasetV6:
    """Sequential RAM preload of int8 data.memmap + mmap hfeat/g16/teacher -> ZERO emb random seeks!"""

    def __init__(self, split: str, view: str, nn_dir: Path, data_dir: Path, f32_dir: Path,
                 hfeat_dir: Path, g16_dir: Path | None, prand_path: Path | None = None,
                 teacher_path: Path | None = None, preload_emb: bool = True):
        t0 = time.time()
        self.split = split
        self.view = view
        sd = nn_dir / split
        self.m = np.load(sd / "m.npy").astype(np.int32)
        self.h = np.load(sd / "h.npy").astype(np.int32)
        self.n_feeds = len(self.m)
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.hco = np.r_[0, np.cumsum(self.h, dtype=np.int64)]
        self.n_cand = int(self.co[-1])

        self.uid = np.load(sd / "user_id.npy").astype(np.int32)
        self.uemb = np.load(sd / "user_embedding.npy")
        self.cat = np.load(sd / "category_id.npy")
        self.ei = np.load(sd / "item_id__embedding_idx.npy")
        self.y = np.load(sd / "target.npy") if (sd / "target.npy").exists() else None
        self.pos = np.load(sd / "pos.npy") if (sd / "pos.npy").exists() else None

        if split == "train" and prand_path is not None and prand_path.exists():
            pr = np.asarray(np.load(prand_path), dtype=np.float32)
            assert len(pr) == self.n_feeds, f"prand len {len(pr)} != {self.n_feeds}"
            self.prod_w = np.clip(1.0 - pr, 0.0, 1.0).astype(np.float32)
        else:
            self.prod_w = np.ones(self.n_feeds, dtype=np.float32)

        if split == "train" and teacher_path is not None and teacher_path.exists():
            self.teacher = np.load(teacher_path, mmap_mode="r")
            assert len(self.teacher) == self.n_cand, f"teacher len {len(self.teacher)} != {self.n_cand}"
        else:
            self.teacher = None

        self.hei = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")
        self.hcat = np.load(sd / "history__category_id.npy", mmap_mode="r")
        self.het = np.load(sd / "history__event_type.npy", mmap_mode="r")
        self.hes = np.load(sd / "history__event_source.npy", mmap_mode="r")

        ed = data_dir / split / "item_embeddings"
        meta = json.loads((ed / "data.meta").read_text())
        mm = np.memmap(ed / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
        if preload_emb:
            self.emb = np.array(mm, copy=True)
            del mm
        else:
            self.emb = mm

        self.f_arrs = []
        for k in (1, 2, 3, 4, 5):
            fp = f32_dir / f"{split}_f{k}.npy"
            if not fp.exists():
                fp = sd / f"f{k}.npy"
            self.f_arrs.append(np.load(fp, mmap_mode="r"))

        hd = hfeat_dir / split
        self.ctx21 = np.load(_pick_hfeat(hd, "ctx21"), mmap_mode="r")
        self.xp = np.load(_pick_hfeat(hd, "xp_imp_c50"), mmap_mode="r")
        if view == "full_g16":
            self.covis3 = np.load(_pick_hfeat(hd, "covis3"), mmap_mode="r")
            gp = (g16_dir / f"{split}_g16.npy") if g16_dir is not None else None
            assert gp is not None and gp.exists(), f"Missing {gp} for full_g16"
            self.g16 = np.load(gp, mmap_mode="r")
            self.n_inp = 40
            self.n_dense = 142
        else:
            self.covis3 = None
            self.g16 = None
            self.n_inp = 21
            self.n_dense = 121

        print(
            f"  [FastTpuSplitV6:{split:5s}] feeds={self.n_feeds:,} rows={self.n_cand:,} "
            f"emb={self.emb.nbytes/1e9:.2f}GB view={view} n_dense={self.n_dense} "
            f"teacher={self.teacher is not None} prand={prand_path is not None and prand_path.exists()} in {time.time()-t0:.1f}s",
            flush=True,
        )

    def pack_batch(self, fids: np.ndarray, M_pad: int, B_pad: int, K_pad: int,
                   scroll_lut: np.ndarray | None = None, is_train: bool = True) -> dict[str, np.ndarray]:
        B_act = len(fids)
        u_emb = np.zeros((B_pad, 128), dtype=np.int8)
        c_emb = np.zeros((B_pad, M_pad, 128), dtype=np.int8)
        c_ok = np.zeros((B_pad, M_pad), dtype=np.bool_)
        c_cat = np.zeros((B_pad, M_pad), dtype=np.int32)
        c_f = np.zeros((B_pad, M_pad, 5), dtype=np.float32)
        c_inp = np.zeros((B_pad, M_pad, self.n_inp), dtype=np.float16)
        c_meta = np.zeros((B_pad, 3), dtype=np.float32)
        c_mask = np.zeros((B_pad, M_pad), dtype=np.bool_)
        c_y = np.zeros((B_pad, M_pad), dtype=np.float32)
        c_sb = np.zeros((B_pad, M_pad), dtype=np.float32)
        c_pos = np.zeros((B_pad, M_pad), dtype=np.float32)
        c_pw = np.zeros((B_pad,), dtype=np.float32)
        c_tsc = np.zeros((B_pad, M_pad), dtype=np.float32)

        h_emb = np.zeros((B_pad, K_pad, 128), dtype=np.int8)
        h_ok = np.zeros((B_pad, K_pad), dtype=np.bool_)
        h_cat = np.zeros((B_pad, K_pad), dtype=np.int32)
        h_et = np.zeros((B_pad, K_pad), dtype=np.int32)
        h_es = np.zeros((B_pad, K_pad), dtype=np.int32)
        h_mask = np.zeros((B_pad, K_pad), dtype=np.bool_)

        row_spans = []
        for bi, fid in enumerate(fids):
            f = int(fid)
            a, b = int(self.co[f]), int(self.co[f + 1])
            M_orig = b - a
            if M_orig > M_pad:
                if is_train and self.y is not None:
                    ys_all = self.y[a:b]
                    pos_idx = np.flatnonzero(ys_all > 0)
                    neg_idx = np.flatnonzero(ys_all <= 0)
                    n_keep_neg = max(0, M_pad - len(pos_idx))
                    step_s = max(1, len(neg_idx) // max(1, n_keep_neg))
                    sel = np.sort(np.concatenate([pos_idx[:M_pad], neg_idx[::step_s][:n_keep_neg]]))[:M_pad]
                    rows = a + sel
                    M = len(rows)
                else:
                    rows = slice(a, a + M_pad)
                    M = M_pad
            else:
                rows = slice(a, b)
                M = M_orig
            row_spans.append((bi, rows if isinstance(rows, np.ndarray) else np.arange(rows.start, rows.stop, dtype=np.int64)))

            u_emb[bi] = self.uemb[f]
            c_meta[bi, 0] = float(M_orig)
            c_meta[bi, 1] = float(int(self.h[f]))
            c_meta[bi, 2] = 1.0 if int(self.uid[f]) == 0 else 0.0

            ei = self.ei[rows]
            ok = ei >= 0
            c_emb[bi, :M] = self.emb[np.maximum(ei, 0)]
            c_ok[bi, :M] = ok
            c_cat[bi, :M] = np.clip(self.cat[rows], 0, N_CATS - 1)
            c_mask[bi, :M] = True

            for k in range(5):
                c_f[bi, :M, k] = np.nan_to_num(self.f_arrs[k][rows], nan=0.0, posinf=0.0, neginf=0.0)

            ctx_r = np.clip(np.nan_to_num(np.asarray(self.ctx21[rows], dtype=np.float32)[:, CTX20_SLICE], nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
            xp_r = np.clip(np.nan_to_num(np.asarray(self.xp[rows], dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
            if self.view == "full_g16":
                cov_r = np.clip(np.nan_to_num(np.asarray(self.covis3[rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
                g16_r = np.clip(np.nan_to_num(np.asarray(self.g16[rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
                c_inp[bi, :M, 0:3] = cov_r.astype(np.float16)
                c_inp[bi, :M, 3] = xp_r.astype(np.float16)
                c_inp[bi, :M, 4:24] = ctx_r.astype(np.float16)
                c_inp[bi, :M, 24:40] = g16_r.astype(np.float16)
            else:
                c_inp[bi, :M, 0:20] = ctx_r.astype(np.float16)
                c_inp[bi, :M, 20] = xp_r.astype(np.float16)

            if self.y is not None:
                c_y[bi, :M] = self.y[rows]
            if self.pos is not None:
                pr_pos = np.asarray(self.pos[rows], dtype=np.int32)
                c_pos[bi, :M] = pr_pos.astype(np.float32)
                c_pw[bi] = self.prod_w[f]
                if scroll_lut is not None:
                    c_sb[bi, :M] = scroll_lut[np.clip(pr_pos, 0, len(scroll_lut) - 1)]
            if self.teacher is not None:
                c_tsc[bi, :M] = np.nan_to_num(np.asarray(self.teacher[rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

            ha, hb = int(self.hco[f]), int(self.hco[f + 1])
            hl = min(hb - ha, K_pad)
            if hl > 0:
                hs = slice(ha, ha + hl)
                hei_r = np.asarray(self.hei[hs], dtype=np.int32)
                hok = hei_r >= 0
                h_emb[bi, :hl] = self.emb[np.maximum(hei_r, 0)]
                h_ok[bi, :hl] = hok
                h_cat[bi, :hl] = np.clip(np.asarray(self.hcat[hs], dtype=np.int32), 0, N_CATS - 1)
                h_et[bi, :hl] = np.clip(np.asarray(self.het[hs], dtype=np.int32), 0, N_EV_TYPES - 1)
                h_es[bi, :hl] = np.clip(np.asarray(self.hes[hs], dtype=np.int32), 0, N_EV_SRCS - 1)
                h_mask[bi, :hl] = True

        return dict(
            u_emb=u_emb, c_emb=c_emb, c_ok=c_ok, c_cat=c_cat, c_f=c_f, c_inp=c_inp, c_meta=c_meta,
            c_mask=c_mask, c_y=c_y, c_sb=c_sb, c_pos=c_pos, c_pw=c_pw, c_tsc=c_tsc,
            h_emb=h_emb, h_ok=h_ok, h_cat=h_cat, h_et=h_et, h_es=h_es, h_mask=h_mask,
            row_spans=row_spans, n_act=B_act,
        )


def _init_linear(key, d_in: int, d_out: int, scale: float = 1.0, zero: bool = False):
    if zero:
        return {"w": jnp.zeros((d_in, d_out), dtype=jnp.float32), "b": jnp.zeros((d_out,), dtype=jnp.float32)}
    std = scale / math.sqrt(d_in)
    return {"w": jax.random.normal(key, (d_in, d_out), dtype=jnp.float32) * std, "b": jnp.zeros((d_out,), dtype=jnp.float32)}


def init_params(key, n_dense: int, d: int = 384, n_heads: int = 8, n_hist_layers: int = 2, n_cand_layers: int = 4, tabm_k: int = 8, plr_k: int = 6):
    ks = jax.random.split(key, 128)
    ki = 0
    def nk():
        nonlocal ki
        k = ks[ki]; ki += 1
        return k

    c_in_dim = n_dense + 128 + 128
    h_ffn = ((int(d * 2.0 * 2 / 3) + 31) // 32) * 32
    p = {
        "cat_emb": jax.random.normal(nk(), (N_CATS, d), dtype=jnp.float32) * 0.02,
        "et_emb": jax.random.normal(nk(), (N_EV_TYPES, d), dtype=jnp.float32) * 0.02,
        "es_emb": jax.random.normal(nk(), (N_EV_SRCS, d), dtype=jnp.float32) * 0.02,
        "rec_emb": jax.random.normal(nk(), (MAX_HIST + 1, d), dtype=jnp.float32) * 0.02,
        "u_proj": _init_linear(nk(), 128, d),
        "h_emb_proj": _init_linear(nk(), 128, d),
        "plr_freq": jax.random.normal(nk(), (n_dense, plr_k), dtype=jnp.float32) * 0.25,
        "plr_fc1": _init_linear(nk(), n_dense * 2 * plr_k, d),
        "plr_fc2": _init_linear(nk(), d, d, zero=True),
        "c_in1": _init_linear(nk(), c_in_dim, d),
        "c_in2": _init_linear(nk(), d, d),
        "c_in_norm": jnp.ones((d,), dtype=jnp.float32),
        "h_blocks": [],
        "ch_blocks": [],
        "c_blocks": [],
        "head_norm": jnp.ones((d,), dtype=jnp.float32),
        "tabm_r": jax.random.normal(nk(), (tabm_k, d), dtype=jnp.float32) * 0.2,
        "tabm_fc1": _init_linear(nk(), d, d),
        "tabm_s": jax.random.normal(nk(), (tabm_k, d), dtype=jnp.float32) * 0.2,
        "tabm_out_w": jnp.zeros((tabm_k, d), dtype=jnp.float32),
        "tabm_out_b": jnp.zeros((tabm_k,), dtype=jnp.float32),
        # Separate Production-Order Auxiliary Head (100% isolated from TabM click head!)
        "pos_norm": jnp.ones((d,), dtype=jnp.float32),
        "pos_fc1": _init_linear(nk(), d, d // 2),
        "pos_fc2": _init_linear(nk(), d // 2, 1, zero=True),
    }
    for _ in range(n_hist_layers):
        p["h_blocks"].append({
            "n1": jnp.ones((d,), dtype=jnp.float32),
            "qkv": _init_linear(nk(), d, 3 * d),
            "out": _init_linear(nk(), d, d, scale=0.5),
            "n2": jnp.ones((d,), dtype=jnp.float32),
            "w12": _init_linear(nk(), d, 2 * h_ffn),
            "w3": _init_linear(nk(), h_ffn, d, scale=0.5),
        })
    # 2x Interleaved C2H Cross-Attention Blocks (stage 0 before C2C, stage 1 mid-way through C2C!)
    for _ in range(2):
        p["ch_blocks"].append({
            "norm_q": jnp.ones((d,), dtype=jnp.float32),
            "norm_kv": jnp.ones((d,), dtype=jnp.float32),
            "q": _init_linear(nk(), d, d),
            "kv": _init_linear(nk(), d, 2 * d),
            "edge1": _init_linear(nk(), 8, n_heads * 2),
            "edge2": _init_linear(nk(), n_heads * 2, n_heads, zero=True),
            "gate": _init_linear(nk(), d, d),
            "out": _init_linear(nk(), d, d, scale=0.5),
        })
    for _ in range(n_cand_layers):
        p["c_blocks"].append({
            "n1": jnp.ones((d,), dtype=jnp.float32),
            "qkv": _init_linear(nk(), d, 3 * d),
            "gate": _init_linear(nk(), d, d),
            "out": _init_linear(nk(), d, d, scale=0.5),
            "e1": _init_linear(nk(), 13, n_heads * 2),
            "e2": _init_linear(nk(), n_heads * 2, n_heads, zero=True),
            "n2": jnp.ones((d,), dtype=jnp.float32),
            "w12": _init_linear(nk(), d, 2 * h_ffn),
            "w3": _init_linear(nk(), h_ffn, d, scale=0.5),
        })
    return p


def _rms(x, g):
    x32 = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + 1e-6)
    return (x32 * inv).astype(x.dtype) * g.astype(x.dtype)


def _lin(x, layer):
    return jnp.dot(x, layer["w"].astype(x.dtype)) + layer["b"].astype(x.dtype)


def _zscore(x, w, cnt):
    mu = jnp.sum(x * w, axis=1, keepdims=True) / cnt
    var = jnp.sum(((x - mu) * w) ** 2, axis=1, keepdims=True) / cnt
    return jnp.clip((x - mu) / (jnp.sqrt(var) + 1e-4), -6.0, 6.0) * w


def _pct_rank(x, mask, cnt):
    mine = x[:, :, None]
    other = x[:, None, :]
    real = mask[:, None, :]
    below = jnp.sum((other < mine) & real, axis=-1).astype(jnp.float32)
    equal = jnp.maximum(jnp.sum((other == mine) & real, axis=-1).astype(jnp.float32) - 1.0, 0.0)
    return ((below + 0.5 * equal) / jnp.maximum(cnt - 1.0, 1.0)) * mask.astype(jnp.float32)


def _unit32(v):
    return v * jax.lax.rsqrt(jnp.sum(v * v, axis=-1, keepdims=True) + 1e-8)


def compute_dense_on_tpu(batch, phi_knots: jax.Array, is_full_g16: bool, st_drop_p: float = 0.0, rng_key=None):
    c_mask = batch["c_mask"]
    h_mask = batch["h_mask"]
    c_cat = batch["c_cat"]
    h_cat = batch["h_cat"]
    h_et = batch["h_et"]
    B, M = c_mask.shape
    K = h_mask.shape[1]
    w_m = c_mask.astype(jnp.float32)
    cnt = jnp.maximum(jnp.sum(w_m, axis=1, keepdims=True), 1.0)

    u_i8 = batch["u_emb"].astype(jnp.float32)
    u_unit32 = _unit32(u_i8)

    c_i8 = batch["c_emb"].astype(jnp.float32)
    c_norm_i8 = jnp.sqrt(jnp.sum(c_i8 * c_i8, axis=-1) + 1e-8)
    c_ok = batch["c_ok"] & c_mask
    c_ok_f = c_ok.astype(jnp.float32)
    c_unit32 = (c_i8 / c_norm_i8[..., None]) * c_ok_f[..., None]

    h_i8 = batch["h_emb"].astype(jnp.float32)
    h_has = batch["h_ok"] & h_mask
    h_has_f = h_has.astype(jnp.float32)
    h_unit32 = _unit32(h_i8) * h_has_f[..., None]

    f32 = jnp.clip(batch["c_f"].astype(jnp.float32), -20.0, 20.0)
    cols = []
    for k in range(5):
        xk = f32[..., k]
        cols.extend([jnp.clip(xk, -5.0, 5.0), _zscore(xk, w_m, cnt), _pct_rank(xk, c_mask, cnt)])

    f1, f2, f3, f4, f5 = f32[..., 0], f32[..., 1], f32[..., 2], f32[..., 3], f32[..., 4]
    xf = jnp.clip(f5 * 62.0, 0.0, 61.999)
    ki = xf.astype(jnp.int32)
    frac = xf - ki.astype(jnp.float32)
    phi5 = phi_knots[ki] + frac * (phi_knots[ki + 1] - phi_knots[ki])
    phi5 = jnp.where(f5 > 0.0, phi5, -1.0)
    cols.extend([
        phi5,
        (f5 == 0.0).astype(jnp.float32),
        (jnp.abs(f5 - (1.0 / 62.0)) < 1e-5).astype(jnp.float32),
        (jnp.abs(f5 - (61.0 / 62.0)) < 1e-5).astype(jnp.float32),
        (f2 == 0.0).astype(jnp.float32),
    ])

    no_emb = 1.0 - c_ok_f
    cols.extend([no_emb, jnp.log1p(c_norm_i8) * c_ok_f])

    cos_u = jnp.einsum("bmd,bd->bm", c_unit32, u_unit32)
    dot_u = jnp.einsum("bmd,bd->bm", c_i8, u_i8) * 1e-4 * c_ok_f
    cols.extend([cos_u, dot_u])

    cos_h = jnp.einsum("bmd,bkd->bmk", c_unit32, h_unit32)
    absent = jnp.float32(-1.5)
    masked_ch = jnp.where(h_has[:, None, :], cos_h, absent)
    n_val = jnp.sum(h_has_f, axis=-1, keepdims=True)
    best = jnp.max(masked_ch, axis=-1)
    best8 = jnp.max(masked_ch[:, :, :8], axis=-1)
    best32 = jnp.max(masked_ch[:, :, :32], axis=-1)
    mean_h = jnp.sum(cos_h * h_has_f[:, None, :], axis=-1) / jnp.maximum(n_val, 1.0)
    smax_raw = jax.nn.logsumexp(jnp.where(h_has[:, None, :], 5.0 * cos_h, -1e4), axis=-1) / 5.0
    smax = jnp.where(n_val > 0.5, smax_raw - jnp.log(jnp.maximum(n_val, 1.0)) / 5.0, absent)
    top3 = jnp.mean(jax.lax.top_k(masked_ch, 3)[0], axis=-1)
    cols.extend([best, best8, best32, mean_h, smax, top3])
    for et in range(1, 11):
        ok_et = h_has & (h_et == et)
        cols.append(jnp.max(jnp.where(ok_et[:, None, :], cos_h, absent), axis=-1))

    same_ch = (c_cat[:, :, None] == h_cat[:, None, :]) & h_mask[:, None, :]
    cat_cnt_h = jnp.sum(same_ch.astype(jnp.float32), axis=-1)
    hlen = batch["c_meta"][:, 1:2]
    log_cc = jnp.log1p(cat_cnt_h)
    cols.extend([log_cc, cat_cnt_h / jnp.maximum(hlen, 1.0)])
    for et in range(1, 11):
        cols.append(jnp.log1p(jnp.sum((same_ch & (h_et == et)[:, None, :]).astype(jnp.float32), axis=-1)))
    slots = jnp.arange(K, dtype=jnp.int32)[None, None, :]
    newest = jnp.min(jnp.where(same_ch, slots, K), axis=-1).astype(jnp.float32)
    cols.append(jnp.where(newest < K, 1.0 / (1.0 + newest), 0.0))

    same_cat_c = (c_cat[:, :, None] == c_cat[:, None, :]) & c_mask[:, None, :]
    feed_share = jnp.sum(same_cat_c.astype(jnp.float32), axis=-1) / cnt
    log_m = jnp.broadcast_to(jnp.log(jnp.maximum(batch["c_meta"][:, 0:1], 1.0)), (B, M))
    log_h = jnp.broadcast_to(jnp.log1p(hlen), (B, M))
    cols.extend([feed_share, log_m, log_h])

    for sig in (cos_u, best, smax, top3, log_cc):
        cols.extend([_zscore(sig, w_m, cnt), _pct_rank(sig, c_mask, cnt)])

    is_anon = jnp.broadcast_to(batch["c_meta"][:, 2:3], (B, M))
    cols.extend([is_anon, is_anon * log_h])

    eye_m = jnp.eye(M, dtype=jnp.bool_)[None, :, :]
    pair_ok = c_ok[:, :, None] & c_ok[:, None, :] & (~eye_m)
    cos_cc = jnp.einsum("bid,bjd->bij", c_unit32, c_unit32)
    cos_cc_v = jnp.where(pair_ok, cos_cc, -2.0)
    top2_cc = jax.lax.top_k(cos_cc_v, 2)[0]
    cc_max1 = jnp.where(top2_cc[..., 0] > -1.5, top2_cc[..., 0], 0.0)
    cc_max2 = jnp.where(top2_cc[..., 1] > -1.5, top2_cc[..., 1], 0.0)
    p_cnt = jnp.maximum(jnp.sum(pair_ok.astype(jnp.float32), axis=-1), 1.0)
    cc_mean = jnp.sum(jnp.where(pair_ok, cos_cc, 0.0), axis=-1) / p_cnt
    cc_cnt07 = jnp.log1p(jnp.sum(((cos_cc > 0.70) & pair_ok).astype(jnp.float32), axis=-1))
    sc_cc = (c_cat[:, :, None] == c_cat[:, None, :]) & pair_ok
    dc_cc = (c_cat[:, :, None] != c_cat[:, None, :]) & pair_ok
    sc_m = jnp.max(jnp.where(sc_cc, cos_cc, -2.0), axis=-1)
    dc_m = jnp.max(jnp.where(dc_cc, cos_cc, -2.0), axis=-1)
    cols.extend([cc_max1, cc_max2, cc_mean, cc_cnt07, jnp.where(sc_m > -1.5, sc_m, 0.0), jnp.where(dc_m > -1.5, dc_m, 0.0)])

    scf_w = same_cat_c.astype(jnp.float32)
    scf_cnt = jnp.maximum(jnp.sum(scf_w, axis=-1), 1.0)
    for sig in (f1, f4, f5, cos_u, best):
        c_mu = jnp.einsum("bij,bj->bi", scf_w, sig) / scf_cnt
        c_mx = jnp.max(jnp.where(same_cat_c, sig[:, None, :], -1e4), axis=-1)
        c_mx = jnp.where(c_mask, c_mx, sig)
        cols.extend([jnp.clip(sig - c_mu, -5.0, 5.0), jnp.clip(sig - c_mx, -5.0, 5.0)])

    idx_k = jnp.arange(K, dtype=jnp.float32)[None, :]
    w85 = (0.85 ** idx_k) * h_has_f
    w95 = (0.95 ** idx_k) * h_has_f
    wtx = (0.90 ** idx_k) * h_has_f * (h_et > 1).astype(jnp.float32)
    wl3 = jnp.array([1.0, 0.7, 0.5], dtype=jnp.float32)[None, :] * h_has_f[:, :3]
    h85 = _unit32(jnp.einsum("bk,bkd->bd", w85, h_unit32))
    h95 = _unit32(jnp.einsum("bk,bkd->bd", w95, h_unit32))
    htx = _unit32(jnp.einsum("bk,bkd->bd", wtx, h_unit32))
    hl3 = _unit32(jnp.einsum("bk,bkd->bd", wl3, h_unit32[:, :3]))
    cos_h85 = jnp.einsum("bmd,bd->bm", c_unit32, h85)
    cos_h95 = jnp.einsum("bmd,bd->bm", c_unit32, h95)
    cos_htx = jnp.einsum("bmd,bd->bm", c_unit32, htx)
    cos_hl3 = jnp.einsum("bmd,bd->bm", c_unit32, hl3)
    cols.extend([cos_h85, cos_h95, cos_htx, cos_hl3, masked_ch[:, :, 0], masked_ch[:, :, 1], masked_ch[:, :, 2], _zscore(cos_h85, w_m, cnt)])

    h_oh = jax.nn.one_hot(h_cat, N_CATS, dtype=jnp.float32) * h_mask[:, :, None].astype(jnp.float32)
    hc_hist = jnp.sum(h_oh, axis=1)
    hc_p = hc_hist / jnp.maximum(jnp.sum(hc_hist, axis=1, keepdims=True), 1.0)
    h_ent = -jnp.sum(hc_p * jnp.log(jnp.maximum(hc_p, 1e-6)), axis=1, keepdims=True) / math.log(N_CATS)
    h_nuniq = jnp.log1p(jnp.sum((hc_hist > 0.5).astype(jnp.float32), axis=1, keepdims=True))
    t2_vals, t2_ids = jax.lax.top_k(hc_hist, 2)
    is_t1 = ((c_cat == t2_ids[:, 0:1]) & (t2_vals[:, 0:1] > 0.5)).astype(jnp.float32)
    is_t2 = ((c_cat == t2_ids[:, 1:2]) & (t2_vals[:, 1:2] > 0.5)).astype(jnp.float32)
    cols.extend([jnp.broadcast_to(h_ent, (B, M)), jnp.broadcast_to(h_nuniq, (B, M)), is_t1, is_t2])

    e_fmean = _unit32(jnp.sum(c_unit32 * c_ok_f[:, :, None], axis=1, keepdims=True))
    cos_fmean = jnp.sum(c_unit32 * e_fmean, axis=-1) * c_ok_f
    f2_sh = jnp.sum(((jnp.abs(f2[:, :, None] - f2[:, None, :]) < 1e-5) & c_mask[:, None, :]).astype(jnp.float32), axis=-1) / cnt
    cols.extend([cos_u * f5, best * f5, cos_fmean, f2_sh])

    base100 = jnp.stack(cols, axis=-1)
    inp = batch["c_inp"].astype(jnp.float32)
    if st_drop_p > 0.0 and rng_key is not None:
        keep = (jax.random.uniform(rng_key, (B, M, 1)) >= st_drop_p).astype(jnp.float32)
        if is_full_g16:
            inp = jnp.concatenate([inp[..., :-16], inp[..., -16:] * keep], axis=-1)
        else:
            inp = jnp.concatenate([inp[..., :-1], inp[..., -1:] * keep], axis=-1)

    if is_full_g16:
        cov0 = inp[..., 0]
        dense_f32 = jnp.concatenate([
            base100, inp,
            jnp.stack([_pct_rank(cov0, c_mask, cnt), _zscore(cov0, w_m, cnt)], axis=-1),
        ], axis=-1)
    else:
        dense_f32 = jnp.concatenate([base100, inp], axis=-1)

    dense_f32 = jnp.nan_to_num(dense_f32, nan=0.0, posinf=0.0, neginf=0.0)
    aux = (u_unit32, c_unit32, h_unit32, f1, f2, f3, f4, f5, cos_u, cos_h, cos_cc, cos_h85, same_ch, same_cat_c)
    return dense_f32, aux


def _apply_c2h(x, seq_h, seq_m, ch_e, blk, n_heads: int, dh: int):
    B, M, D = x.shape
    K1 = seq_h.shape[1]
    bf = x.dtype
    ch_bias = _lin(jax.nn.gelu(_lin(ch_e, blk["edge1"])), blk["edge2"]).transpose(0, 3, 1, 2)
    ch_bias_all = jnp.concatenate([jnp.zeros((B, n_heads, M, 1), dtype=bf), ch_bias], axis=-1)
    hq = _rms(x, blk["norm_q"])
    hkv = _rms(seq_h, blk["norm_kv"])
    q = _lin(hq, blk["q"]).reshape(B, M, n_heads, dh).transpose(0, 2, 1, 3)
    kv = _lin(hkv, blk["kv"]).reshape(B, K1, 2, n_heads, dh)
    k, v = kv[:, :, 0].transpose(0, 2, 1, 3), kv[:, :, 1].transpose(0, 2, 1, 3)
    att = jnp.einsum("bhmd,bhkd->bhmk", q.astype(jnp.float32), k.astype(jnp.float32)) * (1.0 / math.sqrt(dh)) + ch_bias_all.astype(jnp.float32)
    att = jnp.where(seq_m[:, None, None, :], att, PADDING_LOGIT)
    w = jax.nn.softmax(att, axis=-1).astype(bf)
    o = jnp.einsum("bhmk,bhkd->bhmd", w, v)
    o = o * jax.nn.sigmoid(_lin(hq, blk["gate"]).reshape(B, M, n_heads, dh).transpose(0, 2, 1, 3))
    return x + _lin(o.transpose(0, 2, 1, 3).reshape(B, M, D), blk["out"])


def _apply_c2c(x, cc_edges, c_mask, blk, n_heads: int, dh: int):
    B, M, D = x.shape
    bf = x.dtype
    hn = _rms(x, blk["n1"])
    qkv = _lin(hn, blk["qkv"]).reshape(B, M, 3, n_heads, dh)
    q, k, v = qkv[:, :, 0].transpose(0, 2, 1, 3), qkv[:, :, 1].transpose(0, 2, 1, 3), qkv[:, :, 2].transpose(0, 2, 1, 3)
    eb = _lin(jax.nn.gelu(_lin(cc_edges, blk["e1"])), blk["e2"]).transpose(0, 3, 1, 2)
    att = jnp.einsum("bhid,bhjd->bhij", q.astype(jnp.float32), k.astype(jnp.float32)) * (1.0 / math.sqrt(dh)) + eb.astype(jnp.float32)
    att = jnp.where(c_mask[:, None, None, :], att, PADDING_LOGIT)
    w = jax.nn.softmax(att, axis=-1).astype(bf)
    o = jnp.einsum("bhij,bhjd->bhid", w, v)
    o = o * jax.nn.sigmoid(_lin(hn, blk["gate"]).reshape(B, M, n_heads, dh).transpose(0, 2, 1, 3))
    x = x + _lin(o.transpose(0, 2, 1, 3).reshape(B, M, D), blk["out"])
    a, b = jnp.split(_lin(_rms(x, blk["n2"]), blk["w12"]), 2, axis=-1)
    return x + _lin(jax.nn.silu(a) * b, blk["w3"])


def forward_model(params, batch, phi_knots: jax.Array, dense_mu: jax.Array, dense_sd: jax.Array,
                  is_full_g16: bool, n_heads: int = 8, st_drop_p: float = 0.0, rng_key=None,
                  return_train_heads: bool = False):
    bf = jnp.bfloat16
    c_mask = batch["c_mask"]
    h_mask = batch["h_mask"]
    c_cat = batch["c_cat"]
    h_cat = batch["h_cat"]
    h_et = batch["h_et"]
    h_es = batch["h_es"]
    B, M = c_mask.shape
    K = h_mask.shape[1]
    D = params["cat_emb"].shape[-1]
    dh = D // n_heads

    dense_raw, aux = compute_dense_on_tpu(batch, phi_knots, is_full_g16, st_drop_p=st_drop_p, rng_key=rng_key)
    u_unit32, c_unit32, h_unit32, f1, f2, f3, f4, f5, cos_u, cos_h, cos_cc, cos_h85, same_ch, same_cat_c = aux

    dense_std = jnp.clip((dense_raw - dense_mu[None, None, :]) / dense_sd[None, None, :], -6.0, 6.0) * c_mask[..., None].astype(jnp.float32)

    ang = (2.0 * math.pi) * dense_std[..., None] * params["plr_freq"][None, None, :, :]
    plr_in = jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1).reshape(B, M, -1).astype(bf)
    plr_out = _lin(jax.nn.silu(_lin(plr_in, params["plr_fc1"])), params["plr_fc2"])

    u_emb = u_unit32.astype(bf)
    h_emb = h_unit32.astype(bf)

    # 1. History Encoder over [User_BOS, Hist_1..K] (up to full K=256!)
    rec_ids = jnp.arange(1, K + 1, dtype=jnp.int32)[None, :]
    h_tok = (
        _lin(h_emb, params["h_emb_proj"])
        + params["cat_emb"].astype(bf)[h_cat]
        + params["et_emb"].astype(bf)[h_et]
        + params["es_emb"].astype(bf)[h_es]
        + params["rec_emb"].astype(bf)[rec_ids]
    )
    u_tok = (_lin(u_emb, params["u_proj"]) + params["rec_emb"].astype(bf)[0])[:, None, :]
    seq_h = jnp.concatenate([u_tok, h_tok], axis=1)
    seq_m = jnp.concatenate([jnp.ones((B, 1), dtype=jnp.bool_), h_mask], axis=1)

    for blk in params["h_blocks"]:
        hn = _rms(seq_h, blk["n1"])
        qkv = _lin(hn, blk["qkv"]).reshape(B, 1 + K, 3, n_heads, dh)
        q, k, v = qkv[:, :, 0].transpose(0, 2, 1, 3), qkv[:, :, 1].transpose(0, 2, 1, 3), qkv[:, :, 2].transpose(0, 2, 1, 3)
        att = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) * (1.0 / math.sqrt(dh))
        att = jnp.where(seq_m[:, None, None, :], att, PADDING_LOGIT)
        w = jax.nn.softmax(att, axis=-1).astype(bf)
        o = jnp.einsum("bhqk,bhkd->bhqd", w, v).transpose(0, 2, 1, 3).reshape(B, 1 + K, D)
        seq_h = seq_h + _lin(o, blk["out"])
        a, b = jnp.split(_lin(_rms(seq_h, blk["n2"]), blk["w12"]), 2, axis=-1)
        seq_h = seq_h + _lin(jax.nn.silu(a) * b, blk["w3"])

    c_prod = (c_unit32 * u_unit32[:, None, :] * 64.0).astype(bf)
    c_in = jnp.concatenate([dense_std.astype(bf), (c_unit32 * 11.3).astype(bf), c_prod], axis=-1)
    x = _rms(
        _lin(jax.nn.gelu(_lin(c_in, params["c_in1"])), params["c_in2"])
        + plr_out
        + params["cat_emb"].astype(bf)[c_cat],
        params["c_in_norm"],
    )

    # Precompute 8-ch C2H & 13-ch C2C edge tensors ONCE
    rec_f = (1.0 / jnp.log2(jnp.arange(K, dtype=jnp.float32) + 2.0))[None, None, :]
    ch_e = jnp.stack([
        cos_h,
        (cos_h > 0.75).astype(jnp.float32),
        (cos_h > 0.88).astype(jnp.float32),
        same_ch.astype(jnp.float32),
        jnp.broadcast_to(rec_f, (B, M, K)),
        jnp.broadcast_to((h_et == 1).astype(jnp.float32)[:, None, :], (B, M, K)),
        jnp.broadcast_to(((h_et == 2) | (h_et == 3)).astype(jnp.float32)[:, None, :], (B, M, K)),
        jnp.broadcast_to((h_et == 4).astype(jnp.float32)[:, None, :], (B, M, K)),
    ], axis=-1).astype(bf)

    dup85 = (cos_cc > 0.85).astype(jnp.float32)
    dup92 = (cos_cc > 0.92).astype(jnp.float32)
    inv_nd = jax.lax.rsqrt(jnp.maximum(2.0 * (1.0 - cos_cc), 1e-4)) * (cos_cc > 0.78).astype(jnp.float32)
    md_rec = jnp.clip((cos_h85[:, :, None] - cos_h85[:, None, :]) * inv_nd, -3.0, 3.0)
    md_usr = jnp.clip((cos_u[:, :, None] - cos_u[:, None, :]) * inv_nd, -3.0, 3.0)
    same_f1 = (jnp.abs(f1[:, :, None] - f1[:, None, :]) < 1e-5).astype(jnp.float32)
    same_f2 = ((jnp.abs(f2[:, :, None] - f2[:, None, :]) < 1e-5) & (f2[:, :, None] > 1e-5)).astype(jnp.float32)
    same_f3 = (jnp.abs(f3[:, :, None] - f3[:, None, :]) < 1e-5).astype(jnp.float32)
    df1 = jnp.clip(f1[:, :, None] - f1[:, None, :], -3.0, 3.0)
    df3 = jnp.clip(f3[:, :, None] - f3[:, None, :], -3.0, 3.0)
    df4 = jnp.clip(f4[:, :, None] - f4[:, None, :], -3.0, 3.0)
    df5 = jnp.clip(f5[:, :, None] - f5[:, None, :], -1.0, 1.0)
    cc_edges = jnp.stack([
        cos_cc, same_cat_c.astype(jnp.float32), dup85, dup92, md_rec, md_usr,
        same_f1, same_f2, same_f3, df1, df3, df4, df5,
    ], axis=-1).astype(bf)

    # 2. Interleaved [C2H #1 -> first half C2C -> C2H #2 -> second half C2C]!
    # Auto-rematerialize (jax.checkpoint) for wide/deep Round-2 models (d>=512 or >=6L) so V5E1 16GB HBM NEVER OOMs!
    n_c = len(params["c_blocks"])
    mid = max(1, n_c // 2)
    use_remat = (D >= 512) or (n_c >= 6)
    c2h_fn = jax.checkpoint(_apply_c2h, static_argnums=(5, 6)) if use_remat else _apply_c2h
    c2c_fn = jax.checkpoint(_apply_c2c, static_argnums=(4, 5)) if use_remat else _apply_c2c
    x = c2h_fn(x, seq_h, seq_m, ch_e, params["ch_blocks"][0], n_heads, dh)
    for blk in params["c_blocks"][:mid]:
        x = c2c_fn(x, cc_edges, c_mask, blk, n_heads, dh)
    x = c2h_fn(x, seq_h, seq_m, ch_e, params["ch_blocks"][1], n_heads, dh)
    for blk in params["c_blocks"][mid:]:
        x = c2c_fn(x, cc_edges, c_mask, blk, n_heads, dh)

    # 3. Strictly FLOAT32 TabM-K8 Click Head
    x32 = x.astype(jnp.float32)
    hn = _rms(x32, params["head_norm"])
    z = hn[:, :, None, :] * (1.0 + params["tabm_r"][None, None, :, :])
    z = jax.nn.gelu(jnp.dot(z, params["tabm_fc1"]["w"]) + params["tabm_fc1"]["b"])
    z = z * (1.0 + params["tabm_s"][None, None, :, :])
    logits_k = jnp.sum(z * params["tabm_out_w"][None, None, :, :], axis=-1) + params["tabm_out_b"][None, None, :]

    if not return_train_heads:
        return jnp.mean(logits_k, axis=-1)

    # 4. Separate FLOAT32 Production-Order Auxiliary Head
    ph = _rms(x32, params["pos_norm"])
    pos_logits = _lin(jax.nn.gelu(_lin(ph, params["pos_fc1"])), params["pos_fc2"])[..., 0]
    return logits_k, pos_logits


def _newton_schulz_5(g: jax.Array) -> jax.Array:
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_shape = g.shape
    transposed = g.shape[0] > g.shape[1]
    x = g.T if transposed else g
    x = x.astype(jnp.bfloat16)
    x = x / (jnp.linalg.norm(x) + 1e-7)
    for _ in range(5):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    x = x.T if transposed else x
    return x.astype(jnp.float32).reshape(orig_shape)


def _path_str(path) -> str:
    return "/".join(str(k.key) if hasattr(k, "key") else (str(k.idx) if hasattr(k, "idx") else str(k)) for k in path)


def _is_muon_key(path) -> bool:
    s = _path_str(path)
    return (
        s.endswith("/w")
        and ("tabm_" not in s)
        and ("pos_fc" not in s)
        and ("_emb" not in s)
        and ("c_in1" not in s)
        and ("plr_fc1" not in s)
        and ("e1" not in s)
        and ("e2" not in s)
        and ("edge1" not in s)
        and ("edge2" not in s)
    )


def init_opt_state(params):
    return {
        "m": jax.tree.map(jnp.zeros_like, params),
        "v": jax.tree.map(jnp.zeros_like, params),
        "step": jnp.array(0, dtype=jnp.int32),
    }


def make_train_step(phi_knots: jax.Array, dense_mu: jax.Array, dense_sd: jax.Array,
                    is_full_g16: bool, n_heads: int, lambda_w: float, st_drop_p: float,
                    teacher_w: float = 0.0, teacher_temp: float = 1.1, pos_temp: float = 10.0, wd: float = 0.015):
    @jax.jit
    def train_step(params, opt_state, batch_ga, lr_muon, lr_adam, pos_w, rng_key):
        def micro_loss_fn(p, mb, mk):
            logits_k, pos_logits = forward_model(
                p, mb, phi_knots, dense_mu, dense_sd, is_full_g16,
                n_heads=n_heads, st_drop_p=st_drop_p, rng_key=mk, return_train_heads=True,
            )
            mask = mb["c_mask"]
            y = mb["c_y"]
            sb = mb["c_sb"]
            n_pos = jnp.sum(y, axis=1, keepdims=True)
            valid_f = (n_pos[:, 0] > 0.5).astype(jnp.float32)
            n_val_f = jnp.maximum(jnp.sum(valid_f), 1.0)
            tgt = y / jnp.maximum(n_pos, 1.0)

            # 1. Exact Pure Scroll-MLE v2 hard-click loss (logits_k + scroll_bias)
            sc_k = logits_k + sb[:, :, None]
            sc_k = jnp.where(mask[:, :, None], sc_k, PADDING_LOGIT)
            lp_k = jax.nn.log_softmax(sc_k, axis=1)
            qsm_f = -jnp.sum(tgt[:, :, None] * lp_k, axis=1)
            loss_qsm = jnp.sum(jnp.mean(qsm_f, axis=-1) * valid_f) / n_val_f

            logits_m = jnp.mean(logits_k, axis=-1)
            loss_hard = loss_qsm
            if lambda_w > 0.0:
                sc_mean = jnp.mean(sc_k, axis=-1)
                ord_i = jax.lax.stop_gradient(jnp.argsort(-sc_mean, axis=1))
                B_sz, M_sz = sc_mean.shape
                rks = jnp.zeros_like(ord_i)
                rks = rks.at[jnp.arange(B_sz)[:, None], ord_i].set(jnp.arange(M_sz)[None, :])
                disc = 1.0 / jnp.log2(rks.astype(jnp.float32) + 2.0)
                pw = y * (1.0 + 0.8 * (1.0 - disc))
                pmass = jnp.sum(pw, axis=1, keepdims=True)
                lp_m = jax.nn.log_softmax(sc_mean, axis=1)
                loss_nd = jnp.sum((-(jnp.sum(pw * lp_m, axis=1) / jnp.maximum(pmass[:, 0], 1.0))) * valid_f) / n_val_f
                loss_hard = (1.0 - lambda_w) * loss_qsm + lambda_w * loss_nd

            # 2. Optional Debiased Clean Super-Teacher KD strictly in debiased relevance space (ZERO scroll bias!)
            if teacher_w > 0.0:
                t_sc = mb["c_tsc"]
                t_p = jax.nn.softmax(jnp.where(mask, t_sc / teacher_temp, PADDING_LOGIT), axis=1) * mask.astype(jnp.float32)
                s_lp_k = jax.nn.log_softmax(jnp.where(mask[:, :, None], logits_k / teacher_temp, PADDING_LOGIT), axis=1)
                kd_f = -jnp.sum(t_p[:, :, None] * s_lp_k, axis=1)
                loss_kd = (jnp.sum(jnp.mean(kd_f, axis=-1) * valid_f) / n_val_f) * (teacher_temp * teacher_temp)
                loss_click = (1.0 - teacher_w) * loss_hard + teacher_w * loss_kd
            else:
                loss_click = loss_hard

            # 3. Separate Production-Order Aux Head: softmax(-pos / 10.0) weighted by (1 - p_random)!
            has_feed = (jnp.sum(mask.astype(jnp.float32), axis=1) > 1.5).astype(jnp.float32)
            p_tgt = jax.nn.softmax(jnp.where(mask, -mb["c_pos"] / pos_temp, PADDING_LOGIT), axis=1) * mask.astype(jnp.float32)
            p_lp = jax.nn.log_softmax(jnp.where(mask, pos_logits, PADDING_LOGIT), axis=1)
            pos_ce = -jnp.sum(p_tgt * p_lp, axis=1)
            pw_feed = mb["c_pw"] * has_feed
            loss_pos = pos_w * jnp.sum(pos_ce * pw_feed) / jnp.maximum(jnp.sum(has_feed), 1.0)

            m_cnt_all = jnp.maximum(jnp.sum(mask.astype(jnp.float32)), 1.0)
            l_reg = 1e-4 * jnp.sum((logits_m ** 2) * mask.astype(jnp.float32)) / m_cnt_all
            return loss_click + loss_pos + l_reg, (loss_qsm, loss_pos)

        val_and_grad = jax.value_and_grad(micro_loss_fn, has_aux=True)
        subkeys = jax.random.split(rng_key, GRAD_ACCUM)

        def scan_body(carry, xs):
            acc_g, acc_l, acc_q, acc_p = carry
            mb, mk = xs
            (lv, (qv, pv)), gv = val_and_grad(params, mb, mk)
            acc_g = jax.tree.map(lambda a, b: a + b, acc_g, gv)
            return (acc_g, acc_l + lv, acc_q + qv, acc_p + pv), None

        z_grads = jax.tree.map(jnp.zeros_like, params)
        (sum_g, sum_l, sum_q, sum_p), _ = jax.lax.scan(
            scan_body, (z_grads, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0)), (batch_ga, subkeys)
        )
        inv_ga = 1.0 / float(GRAD_ACCUM)
        grads = jax.tree.map(lambda g: g * inv_ga, sum_g)
        loss = sum_l * inv_ga
        qsm_val = sum_q * inv_ga
        pos_val = sum_p * inv_ga

        gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)) + 1e-12)
        gscale = jnp.minimum(1.0, 2.0 / gnorm)
        grads = jax.tree.map(lambda g: g * gscale, grads)

        step = opt_state["step"] + 1
        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.98 ** step

        leaves_p, treedef = jax.tree_util.tree_flatten_with_path(params)
        leaves_g = jax.tree.leaves(grads)
        leaves_m = jax.tree.leaves(opt_state["m"])
        leaves_v = jax.tree.leaves(opt_state["v"])
        np_l, nm_l, nv_l = [], [], []
        for (path, pv), gv, mv, vv in zip(leaves_p, leaves_g, leaves_m, leaves_v):
            if pv.ndim == 2 and _is_muon_key(path):
                m_new = 0.95 * mv + gv
                g_nes = gv + 0.95 * m_new
                orth = _newton_schulz_5(g_nes)
                row_rms = jnp.sqrt(jnp.mean(orth * orth, axis=-1, keepdims=True) + 1e-8)
                v_new = 0.95 * vv + 0.05 * (row_rms * row_rms)
                v_hat = v_new / (1.0 - 0.95 ** step)
                orth_n = orth / (jnp.sqrt(v_hat) + 1e-7)
                orth_n = orth_n * (jnp.linalg.norm(orth) / (jnp.linalg.norm(orth_n) + 1e-7))
                scale = 0.2 * math.sqrt(max(pv.shape[0], pv.shape[1]))
                pn = pv * (1.0 - lr_muon * wd) - lr_muon * scale * orth_n
                np_l.append(pn); nm_l.append(m_new); nv_l.append(v_new)
            else:
                m_new = 0.9 * mv + 0.1 * gv
                v_new = 0.98 * vv + 0.02 * (gv * gv)
                w_dec = wd if pv.ndim >= 2 else 0.0
                pn = pv * (1.0 - lr_adam * w_dec) - lr_adam * (m_new / bc1) / (jnp.sqrt(v_new / bc2) + 1e-8)
                np_l.append(pn); nm_l.append(m_new); nv_l.append(v_new)
        new_params = jax.tree.unflatten(treedef, np_l)
        new_opt = {"m": jax.tree.unflatten(treedef, nm_l), "v": jax.tree.unflatten(treedef, nv_l), "step": step}
        return new_params, new_opt, loss, qsm_val, pos_val, gnorm

    return train_step


def make_eval_step(phi_knots: jax.Array, dense_mu: jax.Array, dense_sd: jax.Array, is_full_g16: bool, n_heads: int):
    @jax.jit
    def eval_step(params, batch):
        return forward_model(
            params, batch, phi_knots, dense_mu, dense_sd, is_full_g16,
            n_heads=n_heads, st_drop_p=0.0, rng_key=None, return_train_heads=False,
        )
    return eval_step


def predict_split_jax(eval_step, params, ds: FastTpuSplitDatasetV6, out_dtype=np.float32, log_every: int = 0) -> np.ndarray:
    out = np.zeros(ds.n_cand, dtype=out_dtype)
    b_map = {i: [] for i in range(len(EVAL_BUCKETS))}
    for f in range(ds.n_feeds):
        mf = int(ds.m[f])
        bi = len(EVAL_BUCKETS) - 1
        for i, (mp, _, _) in enumerate(EVAL_BUCKETS):
            if mf <= mp:
                bi = i; break
        b_map[bi].append(f)

    t0 = time.time()
    n_done = 0
    tot_chunks = sum((len(b_map[i]) + EVAL_BUCKETS[i][1] - 1) // EVAL_BUCKETS[i][1] for i in range(len(EVAL_BUCKETS)))
    for bi, (mp, bs, kp) in enumerate(EVAL_BUCKETS):
        fids = b_map[bi]
        if not fids:
            continue
        for s in range(0, len(fids), bs):
            chunk = np.asarray(fids[s:s + bs], dtype=np.int32)
            pack = ds.pack_batch(chunk, mp, bs, kp, scroll_lut=None, is_train=False)
            row_spans = pack.pop("row_spans"); pack.pop("n_act")
            sc = np.asarray(eval_step(params, jax.device_put(pack)), dtype=np.float32)
            for idx_b, rows in row_spans:
                out[rows] = sc[idx_b, :len(rows)].astype(out_dtype)
                f_id = int(chunk[idx_b])
                a, b_end = int(ds.co[f_id]), int(ds.co[f_id + 1])
                if b_end - a > len(rows):
                    out[a + len(rows):b_end] = np.asarray(float(sc[idx_b, :len(rows)].min()) - 0.5, dtype=out_dtype)
            n_done += 1
            if log_every > 0 and (n_done % log_every == 0 or n_done == tot_chunks):
                print(f"  [predict {ds.split}] {n_done:6d}/{tot_chunks} ({100*n_done/tot_chunks:5.1f}%) in {(time.time()-t0)/60:.1f}m", flush=True)
    return out


def iter_ga_chunks(ds: FastTpuSplitDatasetV6, seed: int, block_size: int = 16384):
    rng = np.random.default_rng(seed)
    n_blocks = (ds.n_feeds + block_size - 1) // block_size
    for b_idx in rng.permutation(n_blocks):
        f0 = int(b_idx) * block_size
        f1 = min(ds.n_feeds, f0 + block_size)
        fids = np.arange(f0, f1, dtype=np.int32)
        rng.shuffle(fids)
        buckets = [[] for _ in range(len(TRAIN_BUCKETS))]
        for f in fids:
            mf = int(ds.m[f])
            bi = len(TRAIN_BUCKETS) - 1
            for i, (mp, _, _) in enumerate(TRAIN_BUCKETS):
                if mf <= mp:
                    bi = i; break
            buckets[bi].append(f)
        emits = []
        for bi, (mp, bs, kp) in enumerate(TRAIN_BUCKETS):
            arr = buckets[bi]
            step_ga = bs * GRAD_ACCUM
            for s in range(0, len(arr) - step_ga + 1, step_ga):
                chunks = [np.asarray(arr[s + g * bs:s + (g + 1) * bs], dtype=np.int32) for g in range(GRAD_ACCUM)]
                emits.append((bi, chunks))
        rng.shuffle(emits)
        for item in emits:
            yield item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", default="full_g16", choices=["full_g16", "poplight"])
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, default=None)
    ap.add_argument("--phi-npz", type=Path, default=ROOT / "runs/v042/f5_physics.npz")
    ap.add_argument("--scroll-npz", type=Path, required=True)
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--prand-path", type=Path, default=None)
    ap.add_argument("--teacher-path", type=Path, default=None)
    ap.add_argument("--teacher-w", type=float, default=0.0)
    ap.add_argument("--teacher-temp", type=float, default=1.1)
    ap.add_argument("--pos-w-start", type=float, default=0.50)
    ap.add_argument("--pos-w-end", type=float, default=0.10)
    ap.add_argument("--st-drop-p", type=float, default=0.08)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--cand-layers", type=int, default=4)
    ap.add_argument("--hist-layers", type=int, default=2)
    ap.add_argument("--lambda-w", type=float, default=0.10)
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr-muon", type=float, default=1.8e-3)
    ap.add_argument("--lr-adam", type=float, default=9e-4)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=6701)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--predict-train-out", type=Path, default=None)
    ap.add_argument("--eval-only-ckpt", type=Path, default=None)
    a = ap.parse_args()

    a.output.mkdir(parents=True, exist_ok=True)
    is_full_g16 = (a.view == "full_g16")
    print(
        f"[JAX-SlateFormer-v6] devices={jax.devices()} | view={a.view} d={a.d} L={a.cand_layers} "
        f"K=256 2xC2H pw={a.pos_w_start}->{a.pos_w_end} tw={a.teacher_w} lw={a.lambda_w} st_drop={a.st_drop_p}",
        flush=True,
    )

    phi_knots = jnp.asarray(np.load(a.phi_npz)["phi_knots"].astype(np.float32))
    beta_mle = np.asarray(np.load(a.scroll_npz)["beta_mle"], dtype=np.float32)
    scroll_lut = (a.scroll_alpha * beta_mle).astype(np.float32)

    tr = FastTpuSplitDatasetV6(
        "train", a.view, a.nn_dir, a.data_dir, a.f32_dir, a.hfeat_dir, a.g16_dir,
        prand_path=a.prand_path, teacher_path=(a.teacher_path if a.teacher_w > 0 else None), preload_emb=True,
    )
    va = FastTpuSplitDatasetV6("val", a.view, a.nn_dir, a.data_dir, a.f32_dir, a.hfeat_dir, a.g16_dir, preload_emb=True)
    te = FastTpuSplitDatasetV6("test", a.view, a.nn_dir, a.data_dir, a.f32_dir, a.hfeat_dir, a.g16_dir, preload_emb=True)
    va_y = np.load(a.nn_dir / "val/target.npy").astype(np.float32)
    va_sic = np.load(a.nn_dir / "val/st_ic.npy").astype(np.float32)
    va_cold_f = np.add.reduceat((va_sic == 0).astype(np.float32), va.co[:-1]) / va.m >= 0.5
    _, _, late_v = val_splits(str(a.nn_dir))

    params = init_params(jax.random.PRNGKey(a.seed), tr.n_dense, d=a.d, n_heads=a.heads, n_hist_layers=a.hist_layers, n_cand_layers=a.cand_layers)
    if a.eval_only_ckpt is not None:
        st_npz = np.load(a.eval_only_ckpt / "dense_stats.npz")
        dense_mu = jnp.asarray(st_npz["mu"].astype(np.float32))
        dense_sd = jnp.asarray(st_npz["sd"].astype(np.float32))
        w_npz = np.load(a.eval_only_ckpt / "best_ema_weights.npz")
        _, treedef = jax.tree_util.tree_flatten(params)
        loaded_leaves = [jnp.asarray(w_npz[f"p{i}"], dtype=jnp.float32) for i in range(len(w_npz.files))]
        ema_params = jax.tree.unflatten(treedef, loaded_leaves)
        eval_step = make_eval_step(phi_knots, dense_mu, dense_sd, is_full_g16, a.heads)
        vp = predict_split_jax(eval_step, ema_params, va)
        nd = ndcg_by_group(va_y, vp, va.m, (None,))["ndcg"]
        print(f"[EVAL-ONLY] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={qsm_loss_np(vp,va_y,va.m,va.m>0):.5f}", flush=True)
        if a.predict_train_out is not None:
            tp_tr = predict_split_jax(eval_step, ema_params, tr, out_dtype=np.float16, log_every=5000)
            a.predict_train_out.parent.mkdir(parents=True, exist_ok=True)
            np.save(a.predict_train_out, tp_tr)
            print(f"[SAVED TRAIN PRED] {a.predict_train_out} shape={tp_tr.shape}", flush=True)
        return

    print(f"[STATS] Computing exact per-column mu/sd for {tr.n_dense} dense cols...", flush=True)
    t_st = time.time()
    @jax.jit
    def _dense_only(batch):
        d_f32, _ = compute_dense_on_tpu(batch, phi_knots, is_full_g16, st_drop_p=0.0, rng_key=None)
        m_f = batch["c_mask"].astype(jnp.float32)[..., None]
        return jnp.sum(d_f32 * m_f, axis=(0, 1)), jnp.sum((d_f32 * d_f32) * m_f, axis=(0, 1)), jnp.sum(m_f)

    # Sample 60 contiguous blocks across train (0.05s disk I/O vs 6m random seeks!)
    starts = np.linspace(0, max(0, tr.n_feeds - 25), 60, dtype=np.int32)
    f_pool = np.concatenate([np.arange(s, s + 24, dtype=np.int32) for s in starts])
    s1 = np.zeros(tr.n_dense, dtype=np.float64)
    s2 = np.zeros(tr.n_dense, dtype=np.float64)
    tot_n = 0.0
    for bi in range(60):
        pk = tr.pack_batch(f_pool[bi * 24:(bi + 1) * 24], 160, 24, 256, scroll_lut=None, is_train=False)
        pk.pop("row_spans"); pk.pop("n_act")
        a1, a2, an = _dense_only(jax.device_put(pk))
        s1 += np.asarray(a1, dtype=np.float64)
        s2 += np.asarray(a2, dtype=np.float64)
        tot_n += float(an)
    mu_np = (s1 / max(tot_n, 1.0)).astype(np.float32)
    sd_np = np.maximum(np.sqrt(np.maximum(s2 / max(tot_n, 1.0) - mu_np.astype(np.float64) ** 2, 1e-6)), 1e-3).astype(np.float32)
    dense_mu = jnp.asarray(mu_np)
    dense_sd = jnp.asarray(sd_np)
    print(f"  [STATS] Done ({int(tot_n):,} rows) in {time.time()-t_st:.1f}s | sd min={sd_np.min():.4f} med={np.median(sd_np):.3f} max={sd_np.max():.2f}", flush=True)

    leaves_p, _ = jax.tree_util.tree_flatten_with_path(params)
    n_tot = sum(x.size for _, x in leaves_p)
    n_muon = sum(x.size for path, x in leaves_p if x.ndim == 2 and _is_muon_key(path))
    print(f"[MODEL] total={n_tot:,} | NorMuon={n_muon:,} ({100*n_muon/n_tot:.1f}%) | AdamW={n_tot-n_muon:,}", flush=True)
    assert n_muon > 5_000_000

    opt_state = init_opt_state(params)
    ema_params = params

    train_step = make_train_step(
        phi_knots, dense_mu, dense_sd, is_full_g16, a.heads, a.lambda_w, a.st_drop_p,
        teacher_w=a.teacher_w, teacher_temp=a.teacher_temp,
    )
    eval_step = make_eval_step(phi_knots, dense_mu, dense_sd, is_full_g16, a.heads)

    def _pack_ga(bi: int, chunks: list[np.ndarray]) -> dict[str, np.ndarray]:
        mp, bs, kp = TRAIN_BUCKETS[bi]
        packs = []
        for ch in chunks:
            pk = tr.pack_batch(ch, mp, bs, kp, scroll_lut=scroll_lut, is_train=True)
            pk.pop("row_spans"); pk.pop("n_act")
            packs.append(pk)
        return {k: np.stack([p[k] for p in packs], axis=0) for k in packs[0].keys()}

    print("[XLA] Pre-compiling 3 fixed GA=4 train buckets (K=128/256)...", flush=True)
    tc0 = time.time()
    rng_k = jax.random.PRNGKey(a.seed + 1337)
    for bi, (mp, bs, kp) in enumerate(TRAIN_BUCKETS):
        tb = time.time()
        dummy_ga = _pack_ga(bi, [np.arange(bs, dtype=np.int32) for _ in range(GRAD_ACCUM)])
        rng_k, sk = jax.random.split(rng_k)
        _, _, lv, _, pv, _ = train_step(
            params, opt_state, jax.device_put(dummy_ga),
            jnp.float32(0.0), jnp.float32(0.0), jnp.float32(a.pos_w_start), sk,
        )
        lv.block_until_ready()
        print(f"  [XLA bucket {bi}: GA={GRAD_ACCUM}x(B={bs},M={mp},K={kp})] compiled in {time.time()-tb:.1f}s (L0={float(lv):.4f}, P0={float(pv):.4f})", flush=True)
    print(f"[XLA] All 3 buckets compiled in {time.time()-tc0:.1f}s!", flush=True)

    est_steps_ep = int(tr.n_cand / (3840 * GRAD_ACCUM))
    tot_steps = a.smoke_steps if a.smoke_steps > 0 else int(est_steps_ep * a.epochs)
    warm_steps = min(600, max(50, tot_steps // 25))
    cd_start = int(tot_steps * 0.72)
    print(f"[SCHED] est_steps/ep={est_steps_ep:,} tot_steps={tot_steps:,} warm={warm_steps} cd_start={cd_start:,}", flush=True)

    def _eval(p_eval, tag: str, step: int, t0: float):
        te0 = time.time()
        vp = predict_split_jax(eval_step, p_eval, va)
        nd = ndcg_by_group(va_y, vp, va.m, (None,))["ndcg"]
        q_all = float(qsm_loss_np(vp, va_y, va.m, va.m > 0))
        q_late = float(qsm_loss_np(vp, va_y, va.m, late_v))
        print(
            f"  [{tag:5s}] step={step:6d} ({(time.time()-t0)/60:5.1f}m) | "
            f"ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} COLD50={nd[va_cold_f].mean():.5f} | "
            f"Q={q_all:.5f} Ql={q_late:.5f} (eval {time.time()-te0:.1f}s)",
            flush=True,
        )
        return q_all, q_late, float(nd.mean()), vp

    q_buf: queue.Queue = queue.Queue(maxsize=8)
    stop_ev = threading.Event()

    def _producer():
        ep = 0
        with ThreadPoolExecutor(max_workers=10) as ex:
            while not stop_ev.is_set():
                pending = []
                for bi, chunks in iter_ga_chunks(tr, seed=a.seed + ep * 97):
                    if stop_ev.is_set():
                        return
                    pending.append(ex.submit(_pack_ga, bi, chunks))
                    if len(pending) >= 12:
                        q_buf.put(pending.pop(0).result())
                for fut in pending:
                    if stop_ev.is_set():
                        return
                    q_buf.put(fut.result())
                ep += 1

    prod_t = threading.Thread(target=_producer, daemon=True)
    prod_t.start()

    best_q = 99.0
    best_ema = ema_params
    t0 = time.time()
    t_log = time.time()
    last_step = 0

    try:
        for step in range(1, tot_steps + 1):
            if step <= warm_steps:
                mult = step / float(warm_steps)
                pw_cur = a.pos_w_start
            elif step < cd_start:
                mult = 1.0
                pw_cur = a.pos_w_start
            else:
                prog = (step - cd_start) / float(max(1, tot_steps - cd_start))
                mult = 0.03 + 0.97 * (1.0 - math.sqrt(prog))  # exact WSD (1 - sqrt) cooldown!
                pw_cur = a.pos_w_start + (a.pos_w_end - a.pos_w_start) * prog

            pack_ga = q_buf.get()
            rng_k, sk = jax.random.split(rng_k)
            params, opt_state, loss_v, qsm_v, pos_v, gn_v = train_step(
                params, opt_state, jax.device_put(pack_ga),
                jnp.float32(a.lr_muon * mult), jnp.float32(a.lr_adam * mult), jnp.float32(pw_cur), sk,
            )
            if step >= 200:
                ema_params = jax.tree.map(lambda e, p: 0.996 * e + 0.004 * p, ema_params, params)
            else:
                ema_params = params

            if step in (10, 50, 200, 500) or step % 250 == 0 or step == tot_steps:
                lv, qv, pv, gnv = float(loss_v), float(qsm_v), float(pos_v), float(gn_v)
                dt = time.time() - t_log
                sps = (step - last_step) / max(dt, 1e-4)
                print(
                    f"  [hb] step={step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | "
                    f"L={lv:.4f} QSM={qv:.4f} POS={pv:.4f} gn={gnv:.2f} | "
                    f"{sps:.2f} opt/s ({sps*15360/1e3:.0f}k cand/s) | lr_m={a.lr_muon*mult:.2e} pw={pw_cur:.2f}",
                    flush=True,
                )
                t_log = time.time(); last_step = step

            if (a.smoke_steps == 0) and (step in (1500,) or step % a.eval_every == 0 or step == tot_steps):
                qa_e, ql_e, nd_e, vp_e = _eval(ema_params, "ema", step, t0)
                if step in (1500, a.eval_every) or step == tot_steps:
                    _eval(params, "raw", step, t0)
                if qa_e < best_q:
                    best_q = qa_e
                    best_ema = ema_params
                    np.save(a.output / "val_pred.npy", vp_e.astype(np.float32))
                    tp = predict_split_jax(eval_step, ema_params, te)
                    np.save(a.output / "test_pred.npy", tp.astype(np.float32))
                    flat_p = {f"p{i}": np.asarray(x, dtype=np.float32) for i, x in enumerate(jax.tree.leaves(ema_params))}
                    np.savez(a.output / "best_ema_weights.npz", **flat_p)
                    np.savez(a.output / "dense_stats.npz", mu=mu_np, sd=sd_np)
                    (a.output / "metrics.json").write_text(json.dumps({
                        "step": step, "Q": qa_e, "Ql": ql_e, "ALL": nd_e,
                        "view": a.view, "d": a.d, "cand_layers": a.cand_layers,
                        "lambda_w": a.lambda_w, "teacher_w": a.teacher_w,
                        "pos_w": [a.pos_w_start, a.pos_w_end],
                    }, indent=2))
                    print(f"    -> NEW BEST SAVED! Q={qa_e:.5f} Ql={ql_e:.5f} ALL={nd_e:.5f}", flush=True)
    finally:
        stop_ev.set()

    if a.smoke_steps > 0:
        _eval(ema_params, "smoke", tot_steps, t0)
    if a.predict_train_out is not None and a.smoke_steps == 0:
        print(f"[PREDICT TRAIN] Scoring 246.7M train rows -> {a.predict_train_out}...", flush=True)
        tp_tr = predict_split_jax(eval_step, best_ema, tr, out_dtype=np.float16, log_every=5000)
        a.predict_train_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(a.predict_train_out, tp_tr)
        print(f"[SAVED TRAIN PRED] {a.predict_train_out} shape={tp_tr.shape}", flush=True)
    print(f"[DONE JAX-SlateFormer-v6 in {(time.time()-t0)/60:.1f}m! best_Q={best_q:.5f}]", flush=True)


if __name__ == "__main__":
    main()
