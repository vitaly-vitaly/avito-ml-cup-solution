"""Counter-Physics v11 Neural f5 Trajectory Transformer (`fj11` — Masked BiGRU + 2-Regime >16m Kernel + 6-Shard Outage-Clean + Stage-A Absorber + val->test Past Bridge + Cavity BP)!

Fixes EVERY verified bug in fj9 / fj10 (P0.4, P1.2, P1.3):
  1. Masked BiGRU (F5TrajTransformerV11):
       - Masks h = h * valid before & after GRU AND uses pack_padded_sequence on active tokens
         so padded / dropped-future slots NEVER leak backward into past/self tokens!
       - Guarantees EXACT zero change on drop_future_mask=True regardless of future token values!
  2. True Empirical >16m 2-Regime Kernel + Exact row_id Self-Exclusion + True Past Stepwise dphi_step
     via tools/lib_f5_traj_extract_v11.so!
  3. 6-Shard Outage-Clean Moscow-Day Windows (~7,333/day matching test 7,149/day) + Un-Memorized L6+M6 Prior
     + Stage-A Non-Future Absorber (fixes -11% memorized-prior shrinkage AND eliminates prior main-effect leakage!).
  4. val -> test Past Observer Bridge (368,962 test rows = 12.7% recover past trajectory tokens!).
  5. Exact Cavity Pass-2 Inference (o_prob = damped Pass-1 posterior on OTHER feeds; self excluded by row_id!).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.f5_future import NN, raw_column
from tools.make_sub_v035 import fixed_hits
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows


def load_extra_ctx_clean(hfeat_dir: Path, split: str, rows: np.ndarray | None = None) -> np.ndarray:
    """Clean zero-luo5 6-col extra ctx matching V12_CAVITY_BP (ctx21[0,1,12], covis3[0,1], xp_imp_c50)."""
    sd = hfeat_dir / split
    ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
    cov = np.load(sd / "covis3.npy", mmap_mode="r")
    xp = np.load(sd / "xp_imp_c50.npy", mmap_mode="r")
    if rows is not None:
        cols = [ctx[rows, 0], ctx[rows, 1], ctx[rows, 12], cov[rows, 0], cov[rows, 1], xp[rows]]
    else:
        cols = [ctx[:, 0], ctx[:, 1], ctx[:, 12], cov[:, 0], cov[:, 1], xp[:]]
    return np.nan_to_num(np.column_stack([np.asarray(c, dtype=np.float32) for c in cols]), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_traj_v11_lib() -> ctypes.CDLL:
    so = Path("tools/lib_f5_traj_extract_v11.so").resolve()
    lib = ctypes.CDLL(str(so))
    I64P, F32P, I32P = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)
    lib.extract_f5_trajectories_v11.argtypes = [
        ctypes.c_int64, I64P, I64P, I64P, F32P, I64P,
        ctypes.c_int64, I64P, I64P, F32P, F32P, I64P,
        F32P, ctypes.c_int, F32P, I32P, ctypes.c_int,
    ]
    return lib


def run_extract_v11(
    lib: ctypes.CDLL,
    q_idx: np.ndarray, q_win: np.ndarray, q_item: np.ndarray, q_ts: np.ndarray, q_f5: np.ndarray, q_rid: np.ndarray,
    o_win: np.ndarray, o_item: np.ndarray, o_ts: np.ndarray, o_f5: np.ndarray, o_prob: np.ndarray, o_rid: np.ndarray,
    phi_knots: np.ndarray,
    max_len: int = 32,
    threads: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64), dtype=np.int64)
    o_grp = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_rid, o_ts, o_grp))
    o_grp_s = np.ascontiguousarray(o_grp[order], dtype=np.int64)
    o_ts_s = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_f5_s = np.ascontiguousarray(o_f5[order], dtype=np.float32)
    o_p_s = np.ascontiguousarray(o_prob[order], dtype=np.float32)
    o_r_s = np.ascontiguousarray(o_rid[order], dtype=np.int64)
    q_sel = np.ascontiguousarray(q_idx, dtype=np.int64)
    out_seq = np.empty((len(q_sel), max_len, 10), dtype=np.float32)
    out_len = np.empty(len(q_sel), dtype=np.int32)
    I64P, F32P, I32P = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32)
    lib.extract_f5_trajectories_v11(
        len(q_sel), q_sel.ctypes.data_as(I64P), q_grp.ctypes.data_as(I64P),
        np.ascontiguousarray(q_ts, dtype=np.int64).ctypes.data_as(I64P),
        np.ascontiguousarray(q_f5, dtype=np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(q_rid, dtype=np.int64).ctypes.data_as(I64P),
        len(o_grp_s), o_grp_s.ctypes.data_as(I64P), o_ts_s.ctypes.data_as(I64P),
        o_f5_s.ctypes.data_as(F32P), o_p_s.ctypes.data_as(F32P), o_r_s.ctypes.data_as(I64P),
        np.ascontiguousarray(phi_knots, dtype=np.float32).ctypes.data_as(F32P),
        int(max_len), out_seq.ctypes.data_as(F32P), out_len.ctypes.data_as(I32P), int(threads),
    )
    return out_seq, out_len


class F5TrajTransformerV11(nn.Module):
    """Strictly-Masked BiGRU + Bidirectional Transformer over Irregular f5 Trajectories (ZERO pad/drop_future leak!)."""

    def __init__(self, n_ctx: int = 28, d: int = 192, heads: int = 4, layers: int = 4, dropout: float = 0.12):
        super().__init__()
        self.cfg = dict(n_ctx=n_ctx, d=d, heads=heads, layers=layers, dropout=dropout)
        self.cat_emb = nn.Embedding(64, d // 2)
        self.ctx_in = nn.Sequential(nn.Linear(n_ctx + d // 2, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.seq_in = nn.Sequential(nn.Linear(10, d), nn.LayerNorm(d), nn.GELU())
        self.gru = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
        enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, seq: torch.Tensor, slen: torch.Tensor, ctx_num: torch.Tensor, cat: torch.Tensor, drop_future_mask: torch.Tensor | None = None):
        B, L, _ = seq.shape
        dev = seq.device
        pad = torch.arange(L, device=dev)[None] >= slen[:, None]
        if drop_future_mask is not None:
            is_fut = seq[..., 2] > 0.5
            fut_drop = is_fut & drop_future_mask[:, None]
            seq = seq.masked_fill(fut_drop[..., None], 0.0)
            pad = pad | fut_drop
        # Since tokens are chronologically ordered (past first, future second), valid tokens are ALWAYS a contiguous prefix!
        active_len = (~pad).sum(dim=1)  # [B]
        no_seq = active_len == 0
        valid = (~pad).float()[..., None]  # [B, L, 1]

        q_tok = self.ctx_in(torch.cat([ctx_num, self.cat_emb(cat.clamp(0, 63))], dim=-1))
        # Zero padded positions BEFORE & AFTER BiGRU + pack_padded_sequence so future/padding NEVER leaks backward!
        h = self.seq_in(seq) * valid
        h_gru = torch.zeros_like(h)
        has_any = active_len > 0
        if has_any.any():
            h_act = h[has_any]
            l_act = active_len[has_any].cpu()
            packed = pack_padded_sequence(h_act, l_act, batch_first=True, enforce_sorted=False)
            out_p, _ = self.gru(packed)
            out_pad, _ = pad_packed_sequence(out_p, batch_first=True, total_length=L)
            h_gru[has_any] = out_pad.to(h.dtype)
        h = (h + h_gru) * valid

        x = torch.cat([q_tok[:, None, :], h], dim=1)
        pad_full = F.pad(pad, (1, 0), value=False)
        x = self.tr(x, src_key_padding_mask=pad_full)
        cls_out = x[:, 0]
        mean_out = (x[:, 1:] * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        max_out = x[:, 1:].masked_fill(pad[..., None], -1e4).amax(1)
        max_out = torch.where(no_seq[:, None], torch.zeros_like(max_out), max_out)
        return self.head(torch.cat([cls_out, mean_out, max_out], dim=-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--prior-val", type=Path, required=True)
    ap.add_argument("--prior-test", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--bp-val-delta", type=Path, default=None, help="Optional v11 Pass-1 val delta for Cavity BP comp_p_k")
    ap.add_argument("--bp-test-delta", type=Path, default=None, help="Optional v11 Pass-1 test delta for Cavity BP comp_p_k")
    ap.add_argument("--no-past-bridge", action="store_true", help="STRICTLY ZERO val->test past observer bridge (v12 parity!)")
    ap.add_argument("--out-prefix", type=str, default="traj_nn_v11", help="Output filename prefix (val_<prefix>.npy)")
    ap.add_argument("--out", type=Path, default=Path("runs/v045/f5_traj_v11_cavity"))
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1110)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)

    lib = load_traj_v11_lib()
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    cache = Path("artifacts/future_counter/v1")
    has_val = ~np.isnan(np.load(cache / "val_x.npy", mmap_mode="r")[:, 0])
    has_test = ~np.isnan(np.load(cache / "test_x.npy", mmap_mode="r")[:, 0])

    # Un-memorized L6+M6 533k train prior (zero shrinkage!)
    feeds = np.load(a.scores_dir / "feeds_533k.npy")
    s_raw = 0.55 * np.load(a.scores_dir / "L6_533k.npy").astype(np.float64) + 0.45 * np.load(a.scores_dir / "M6_533k.npy").astype(np.float64)
    val_prior = np.load(a.prior_val).astype(np.float64)
    test_prior = np.load(a.prior_test).astype(np.float64)

    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_f, ts_f = m_all[feeds], ts_all[feeds]
    win_f, rem_h_f = assign_outage_clean_windows(ts_f)
    keep_f = win_f >= 0
    rows_all = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    row_keep = np.repeat(keep_f, m_f)
    m_fk, ts_fk, win_fk, rem_h_fk = m_f[keep_f], ts_f[keep_f], win_f[keep_f], rem_h_f[keep_f]
    rows = rows_all[row_keep]
    s_raw = s_raw[row_keep]
    del rows_all, row_keep

    m_r = np.repeat(m_fk, m_fk).astype(np.float64)
    ts_r = np.repeat(ts_fk, m_fk)
    win_r = np.repeat(win_fk, m_fk)
    rem_h_r = np.repeat(rem_h_fk, m_fk)
    y_r = np.asarray(load_tr("target")[rows], dtype=np.float32)
    item_r = np.asarray(load_tr("item_id")[rows])
    cat_r = np.asarray(load_tr("category_id")[rows], dtype=np.int64)
    f4_r = raw_column("train", "f4")[rows]
    f5_r = raw_column("train", "f5")[rows]

    Xc = np.column_stack([s_raw, np.log(m_r), np.ones(len(rows))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)), [1.0, 0.0, 0.0], method="BFGS").x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
    del Xc, s_raw

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    Xv_c = np.column_stack([val_prior, np.log(np.repeat(val_m, val_m).astype(np.float64)), np.ones(len(val_y))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0, Xv_c @ w) - val_y * (Xv_c @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_init = (Xv_c @ w_vc).astype(np.float64)
    test_init = (w_vc[0] * test_prior + w_vc[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_vc[2]).astype(np.float64)
    del Xv_c

    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    def make_cav_p(raw_init, bp_path, has_m, hits_m):
        lg = raw_init.copy()
        if bp_path is not None and bp_path.exists():
            lg = lg + 0.65 * np.where(has_m, np.load(bp_path).astype(np.float64), 0.0)
        p = expit(np.clip(lg, -20.0, 20.0)).astype(np.float32)
        p[hits_m > 0.5] = 0.95
        return p

    val_obs_p = make_cav_p(val_init, a.bp_val_delta, has_val, hits_v)
    test_obs_p = make_cav_p(test_init, a.bp_test_delta, has_test, hits_t)

    def build_sp(sp, raw_init, obs_p, m, has_m, past_bridge=None):
        ts_f_s = np.load(f"{NN}/{sp}/timestamp.npy").astype(np.int64)
        ts = np.repeat(ts_f_s, m)
        item = np.load(f"{NN}/{sp}/item_id.npy")
        cat = np.load(f"{NN}/{sp}/category_id.npy").astype(np.int64)
        f5, f4 = raw_column(sp, "f5"), raw_column(sp, "f4")
        rem_h = ((int(ts_f_s.max()) - ts) / 3600.0).astype(np.float32)
        ctx = build_context(
            ts, cat, np.load(f"{NN}/{sp}/st_ic.npy"), np.load(f"{NN}/{sp}/st_ip.npy"),
            np.load(f"{NN}/{sp}/pq_u.npy"), np.load(f"{NN}/{sp}/pq_t1.npy"), np.load(f"{NN}/{sp}/pq_tx.npy"),
            raw_init, m,
        )
        ex6 = load_extra_ctx_clean(a.hfeat_dir, sp, None)
        ctx_num = np.column_stack([
            ctx[:, :-1], ex6, rem_h, f4, f5,
            (f5 == 0).astype(np.float32),
            (np.abs(f5 - 1 / 62) < 1e-5).astype(np.float32),
            (np.abs(f5 - 61 / 62) < 1e-5).astype(np.float32),
        ]).astype(np.float32)
        win = np.zeros(len(item), dtype=np.int64)
        rid = np.arange(len(item), dtype=np.int64)
        if past_bridge is not None:
            o_win = np.concatenate([past_bridge["win"], win])
            o_item = np.concatenate([past_bridge["item"], item])
            o_ts = np.concatenate([past_bridge["ts"], ts])
            o_f5 = np.concatenate([past_bridge["f5"], f5])
            o_p = np.concatenate([past_bridge["prob"], obs_p])
            o_rid = np.concatenate([past_bridge["rid"], rid])
        else:
            o_win, o_item, o_ts, o_f5, o_p, o_rid = win, item, ts, f5, obs_p, rid
        sel = np.flatnonzero(has_m)
        seq, slen = run_extract_v11(lib, sel, win, item, ts, f5, rid, o_win, o_item, o_ts, o_f5, o_p, o_rid, phi_knots, 32, a.threads)
        return sel, seq, slen, ctx_num[sel], cat[sel]

    val_bridge = dict(
        win=np.zeros(len(val_y), dtype=np.int64),
        item=np.load(f"{NN}/val/item_id.npy"),
        ts=np.repeat(np.load(f"{NN}/val/timestamp.npy").astype(np.int64), val_m),
        f5=raw_column("val", "f5"),
        prob=val_obs_p,
        rid=-1 - np.arange(len(val_y), dtype=np.int64),
    )
    sel_v, seq_v, slen_v, ctx_v, cat_v = build_sp("val", val_init, val_obs_p, val_m, has_val)
    sel_t, seq_t, slen_t, ctx_t, cat_t = build_sp(
        "test", test_init, test_obs_p, test_m, has_test, past_bridge=(None if a.no_past_bridge else val_bridge)
    )
    print(f"[fj11] Extracted val={seq_v.shape} test={seq_t.shape} n_ctx={ctx_v.shape[1]} past_bridge={not a.no_past_bridge} in {time.time()-t0:.1f}s", flush=True)

    tr_ctx = build_context(
        ts_r, cat_r,
        np.asarray(load_tr("st_ic")[rows]), np.asarray(load_tr("st_ip")[rows]),
        np.asarray(load_tr("pq_u")[rows]), np.asarray(load_tr("pq_t1")[rows]), np.asarray(load_tr("pq_tx")[rows]),
        tr_init, m_fk,
    )
    tr_ex6 = load_extra_ctx_clean(a.hfeat_dir, "train", rows)
    tr_ctx_num = np.column_stack([
        tr_ctx[:, :-1], tr_ex6, rem_h_r, f4_r, f5_r,
        (f5_r == 0).astype(np.float32),
        (np.abs(f5_r - 1 / 62) < 1e-5).astype(np.float32),
        (np.abs(f5_r - 61 / 62) < 1e-5).astype(np.float32),
    ]).astype(np.float32)
    del tr_ctx, tr_ex6
    malloc_trim()

    # 6-shard outage-clean extraction (matching test 7.15k/day!)
    rng = np.random.default_rng(11046)
    shard_r = np.repeat(rng.integers(0, 6, size=len(m_fk)), m_fk)
    seq_l, slen_l, ctx_l, cat_l, y_l, init_l = [], [], [], [], [], []
    for sh in range(6):
        ms = shard_r == sh
        idx_ms = np.flatnonzero(ms)
        rid_s = np.arange(len(idx_ms), dtype=np.int64)
        grp = win_r[ms].astype(np.int64) * (1 << 31) + item_r[ms].astype(np.int64)
        _, inv, cnt = np.unique(grp, return_inverse=True, return_counts=True)
        cand_loc = np.flatnonzero(cnt[inv] >= 2)
        sq, sl = run_extract_v11(
            lib, cand_loc, win_r[ms], item_r[ms], ts_r[ms], f5_r[ms], rid_s,
            win_r[ms], item_r[ms], ts_r[ms], f5_r[ms], tr_prob[ms], rid_s, phi_knots, 32, a.threads,
        )
        has_fut = (sq[:, :, 2] > 0.5).any(axis=1)
        keep_g = idx_ms[cand_loc[has_fut]]
        seq_l.append(sq[has_fut]); slen_l.append(sl[has_fut])
        ctx_l.append(tr_ctx_num[keep_g]); cat_l.append(cat_r[keep_g])
        y_l.append(y_r[keep_g]); init_l.append(tr_init[keep_g].astype(np.float32))
        print(f"  Shard {sh+1}/6: has_fut={has_fut.sum():,} ({time.time()-t0:.1f}s)", flush=True)

    seq_tr = np.concatenate(seq_l, axis=0)
    slen_tr = np.concatenate(slen_l, axis=0)
    c_tr_raw = np.concatenate(ctx_l, axis=0)
    cat_sel = np.concatenate(cat_l, axis=0)
    y_sel = np.concatenate(y_l, axis=0)
    init_sel = np.concatenate(init_l, axis=0)
    del seq_l, slen_l, ctx_l, cat_l, y_l, init_l, tr_ctx_num, rows, m_r, ts_r, y_r, item_r, cat_r, f4_r, f5_r, tr_init, tr_prob, win_r, rem_h_r, shard_r
    malloc_trim()

    mu_c = np.nanmean(c_tr_raw, axis=0).astype(np.float32)
    sd_c = np.maximum(np.nanstd(c_tr_raw, axis=0), 1e-4).astype(np.float32)
    norm_c = lambda x: np.clip(np.nan_to_num((x - mu_c) / sd_c, nan=0.0), -8.0, 8.0)
    c_tr, c_va, c_te = norm_c(c_tr_raw), norm_c(ctx_v), norm_c(ctx_t)
    del c_tr_raw
    malloc_trim()
    print(f"[fj11] Train rows={len(y_sel):,} clicks={int(y_sel.sum()):,} ({time.time()-t0:.1f}s)", flush=True)

    @torch.inference_mode()
    def pred_pure(mdl, sq_a, sl_a, cn_a, ct_a):
        mdl.eval()
        out = np.empty(len(sq_a), np.float32)
        for s in range(0, len(sq_a), 4096):
            e = min(s + 4096, len(sq_a))
            sq = torch.from_numpy(sq_a[s:e]).to(dev)
            sl = torch.from_numpy(sl_a[s:e]).to(dev)
            cn = torch.from_numpy(cn_a[s:e]).to(dev)
            ct = torch.from_numpy(ct_a[s:e]).to(dev)
            dm = torch.ones(e - s, dtype=torch.bool, device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p_full = mdl(sq, sl, cn, ct, None)
                p_null = mdl(sq, sl, cn, ct, dm)
            out[s:e] = (p_full - p_null).float().cpu().numpy()
        return out

    fit_v, tune_v, late_v = val_splits(NN)
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)

    dv_ens = np.zeros(len(val_y), np.float64)
    dt_ens = np.zeros(len(test_init), np.float64)
    for si in range(a.n_seeds):
        sd = a.seed + si * 37
        torch.manual_seed(sd)
        rng_s = np.random.default_rng(sd)
        mdl = F5TrajTransformerV11(n_ctx=c_tr.shape[1], d=a.d, heads=4, layers=a.layers, dropout=0.12).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.02, fused=(dev.type == "cuda"))
        ema = {k: v.detach().clone().float() for k, v in mdl.state_dict().items()}
        n_steps = a.epochs * ((len(y_sel) + a.bs - 1) // a.bs)
        step = 0
        for ep in range(a.epochs):
            perm = rng_s.permutation(len(y_sel))
            mdl.train()
            for s in range(0, len(y_sel), a.bs):
                idx = perm[s : s + a.bs]
                step += 1
                lr_now = a.lr * min(1.0, step / max(100, n_steps // 15)) * 0.5 * (1.0 + np.cos(np.pi * step / n_steps))
                for g in opt.param_groups:
                    g["lr"] = float(lr_now)
                sq = torch.from_numpy(seq_tr[idx]).to(dev)
                sl = torch.from_numpy(slen_tr[idx]).to(dev)
                cn = torch.from_numpy(c_tr[idx]).to(dev)
                ct = torch.from_numpy(cat_sel[idx]).to(dev)
                yb = torch.from_numpy(y_sel[idx]).to(dev)
                ib = torch.from_numpy(init_sel[idx]).to(dev)
                # 25% random future-drop so null-future baseline is well-calibrated (Stage-A style!)
                dm = torch.rand(len(idx), device=dev) < 0.25
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pred = mdl(sq, sl, cn, ct, dm)
                    loss = F.binary_cross_entropy_with_logits(ib + pred, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                d_ema = min(0.995, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for k, v in mdl.state_dict().items():
                        if v.is_floating_point():
                            ema[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                        else:
                            ema[k].copy_(v)
        mdl.load_state_dict({k: v.to(mdl.state_dict()[k].dtype) for k, v in ema.items()})
        pv = np.zeros(len(val_y), np.float64); pt = np.zeros(len(test_init), np.float64)
        pv[sel_v] = pred_pure(mdl, seq_v, slen_v, c_va, cat_v)
        pt[sel_t] = pred_pure(mdl, seq_t, slen_t, c_te, cat_t)
        dv_ens += pv / a.n_seeds
        dt_ens += pt / a.n_seeds
        obs_ll = float(np.mean(np.logaddexp(0.0, val_init[has_val] + pv[has_val]) - val_y[has_val] * (val_init[has_val] + pv[has_val])))
        print(f"  [Seed {si+1}/{a.n_seeds}] OBS_ll={obs_ll:.6f} std_v={pv[has_val].std():.4f} std_t={pt[pub_r & has_test].std():.4f} ({time.time()-t0:.0f}s)", flush=True)

    obs_ll = float(np.mean(np.logaddexp(0.0, val_init[has_val] + dv_ens[has_val]) - val_y[has_val] * (val_init[has_val] + dv_ens[has_val])))
    nd = ndcg_by_group(val_y, val_init + dv_ens, val_m, (None,))["ndcg"]
    q_all = qsm_loss_np(val_init + dv_ens, val_y, val_m, val_m > 0)
    q_base = qsm_loss_np(val_init, val_y, val_m, val_m > 0)
    ts_vf = np.load(f"{NN}/val/timestamp.npy").astype(np.int64)
    day_v = (ts_vf + 10800) // 86400
    d22, d24 = day_v == day_v.min(), day_v == day_v.max()
    nd0 = ndcg_by_group(val_y, val_init, val_m, (None,))["ndcg"]
    print(
        f"[{a.out_prefix} DONE] VAL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) late={nd[late_v].mean():.5f} "
        f"d22={nd[d22].mean()-nd0[d22].mean():+.5f} d24={nd[d24].mean()-nd0[d24].mean():+.5f} "
        f"dQ={q_all-q_base:+.5f} OBS_ll={obs_ll:.6f} "
        f"| std_v={dv_ens[has_val].std():.4f} std_tp={dt_ens[pub_r & has_test].std():.4f} std_pr={dt_ens[(~pub_r) & has_test].std():.4f} "
        f"q99_t={np.quantile(dt_ens[pub_r & has_test], 0.99):+.3f} PUB_mu={dt_ens[pub_r & has_test].mean():+.4f} PRIV_mu={dt_ens[(~pub_r) & has_test].mean():+.4f}",
        flush=True,
    )
    np.save(a.out / f"val_{a.out_prefix}.npy", dv_ens.astype(np.float32))
    np.save(a.out / f"test_{a.out_prefix}.npy", dt_ens.astype(np.float32))


if __name__ == "__main__":
    main()
