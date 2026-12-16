"""GPU Neural f5 Trajectory Transformer (Irregular-Time Attention over Raw (dt_k, phi_k, comp_p_k, F_lat_k) Sequences)!
Genuinely distinct neural paradigm attacking Public LB's highest-leverage signal (+0.180 oracle ceiling, 2.5x Public multiplier!).
Trains on 122k (or 533k!) randomized feeds with exact Stage-A calibrated init_score (true log-likelihood ratio residual!).
Runs 4-window OOF + full val/test in ~8-12 minutes on RTX 4090!
"""

import argparse
import ctypes
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn

from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits


class F5TrajTransformer(nn.Module):
    """Bidirectional Transformer + BiGRU over irregular observer sequence [B, L, 10] conditioned on query context."""

    def __init__(self, n_ctx=22, d=128, heads=4, layers=3, dropout=0.12):
        super().__init__()
        self.cfg = dict(n_ctx=n_ctx, d=d, heads=heads, layers=layers, dropout=dropout)
        self.cat_emb = nn.Embedding(64, d // 2)
        self.ctx_in = nn.Sequential(nn.Linear(n_ctx + d // 2, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.seq_in = nn.Sequential(nn.Linear(10, d), nn.LayerNorm(d), nn.GELU())
        self.gru = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, seq, slen, ctx_num, cat, drop_future_mask=None):
        # seq: [B, L, 10], slen: [B], ctx_num: [B, n_ctx], cat: [B]
        B, L, _ = seq.shape
        dev = seq.device
        pad = torch.arange(L, device=dev)[None] >= slen[:, None]
        if drop_future_mask is not None:
            is_fut = seq[..., 2] > 0.5
            fut_drop = is_fut & drop_future_mask[:, None]
            seq = seq.masked_fill(fut_drop[..., None], 0.0)
            pad = pad | fut_drop
        no_seq = (~pad).sum(1) == 0
        q_tok = self.ctx_in(torch.cat([ctx_num, self.cat_emb(cat.clamp(0, 63))], dim=-1))  # [B, d]
        h = self.seq_in(seq)
        h_gru, _ = self.gru(h)
        h = h + h_gru
        x = torch.cat([q_tok[:, None, :], h], dim=1)  # [B, 1+L, d]
        pad_full = F.pad(pad, (1, 0), value=False)
        x = self.tr(x, src_key_padding_mask=pad_full)
        cls_out = x[:, 0]
        valid = (~pad).float()[..., None]
        mean_out = (x[:, 1:] * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        max_out = x[:, 1:].masked_fill(pad[..., None], -1e4).amax(1)
        max_out = torch.where(no_seq[:, None], torch.zeros_like(max_out), max_out)
        return self.head(torch.cat([cls_out, mean_out, max_out], dim=-1)).squeeze(-1)


def run_extract(lib, q_idx, q_win, q_item, q_ts, q_f5, o_win, o_item, o_ts, o_f5, o_prob, phi_knots, max_len=32, threads=12):
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64), dtype=np.int64)
    o_grp = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_ts, o_grp))
    o_grp_s = np.ascontiguousarray(o_grp[order], dtype=np.int64)
    o_ts_s = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_f5_s = np.ascontiguousarray(o_f5[order], dtype=np.float32)
    o_p_s = np.ascontiguousarray(o_prob[order], dtype=np.float32)
    q_sel = np.ascontiguousarray(q_idx, dtype=np.int64)
    out_seq = np.empty((len(q_sel), max_len, 10), dtype=np.float32)
    out_len = np.empty(len(q_sel), dtype=np.int32)
    lib.extract_f5_trajectories(
        len(q_sel), q_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        np.ascontiguousarray(q_ts, dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        np.ascontiguousarray(q_f5, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(o_grp_s), o_grp_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_ts_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_f5_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        o_p_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        np.ascontiguousarray(phi_knots, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(max_len),
        out_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(threads),
    )
    return out_seq, out_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("runs/v042/f5_traj_nn"))
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)

    lib = ctypes.CDLL(str(Path("tools/lib_f5_traj_extract.so").resolve()))
    lib.extract_f5_trajectories.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    cache = Path("artifacts/future_counter/v1")
    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    has_tr = ~np.isnan(tr_x_old[:, 0])
    has_val = ~np.isnan(np.load(cache / "val_x.npy", mmap_mode="r")[:, 0])
    has_test = ~np.isnan(np.load(cache / "test_x.npy", mmap_mode="r")[:, 0])

    # Calibrated raw_init on train, val, test
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float64)) - 0.070620
    tr_prob = expit(np.clip(tr_raw_init, -20, 20)).astype(np.float32)

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    v023_zv, v023_zt = np.load(cache / "val_z.npy"), np.load(cache / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    v35_zv, v35_zt = v023_zv + 0.075 * (M_zv - L_zv), v023_zt + 0.075 * (M_zt - L_zt)
    mu_rv, sd_rv = raw_ens_stats("val", val_m)
    mu_rt, sd_rt = raw_ens_stats("test", test_m)
    Xv_cal = np.column_stack([v35_zv * sd_rv, mu_rv, np.ones(len(val_y))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - val_y * (Xv_cal @ w)), [1, 1, 0], method="BFGS").x
    val_init = Xv_cal @ w_cal
    test_init = w_cal[0] * (v35_zt * sd_rt) + w_cal[1] * mu_rt + w_cal[2]
    tau_g, _ = fit_init(v35_zv, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))
    tau_fv75 = 0.25 * tau_g + 0.75 * (w_cal[0] * sd_rv)

    def build_split_ctx_seq(sp, raw_init, m, has_m):
        ts = np.repeat(np.load(f"{NN}/{sp}/timestamp.npy").astype(np.int64), m)
        item = np.load(f"{NN}/{sp}/item_id.npy")
        cat = np.load(f"{NN}/{sp}/category_id.npy")
        f5 = raw_column(sp, "f5")
        f4 = np.load(f"{NN}/{sp}/f4.npy").astype(np.float32)
        x_old = np.load(cache / f"{sp}_x.npy", mmap_mode="r")
        rem_h = np.asarray(x_old[:, 21], dtype=np.float32)
        ctx = build_context(
            ts, cat, np.load(f"{NN}/{sp}/st_ic.npy"), np.load(f"{NN}/{sp}/st_ip.npy"),
            np.load(f"{NN}/{sp}/pq_u.npy"), np.load(f"{NN}/{sp}/pq_t1.npy"), np.load(f"{NN}/{sp}/pq_tx.npy"),
            raw_init, m,
        )
        # Drop cat col from ctx_num; add rem_h, f4, f5, is_cold, is_zero, is_cap, raw_init!
        cat_col = cat.astype(np.int64)
        ctx_num = np.column_stack([ctx[:, :-1], rem_h, f4, f5, (f5 == 0).astype(np.float32), (np.abs(f5 - 1/62) < 1e-5).astype(np.float32), (np.abs(f5 - 61/62) < 1e-5).astype(np.float32)]).astype(np.float32)
        win = np.zeros(len(item), dtype=np.int64)
        prob = expit(np.clip(raw_init, -20, 20)).astype(np.float32)
        sel = np.flatnonzero(has_m)
        seq, slen = run_extract(lib, sel, win, item, ts, f5, win, item, ts, f5, prob, phi_knots, 32, a.threads)
        return sel, seq, slen, ctx_num[sel], cat_col[sel]

    sel_v, seq_v, slen_v, ctx_v, cat_v = build_split_ctx_seq("val", val_init, val_m, has_val)
    sel_t, seq_t, slen_t, ctx_t, cat_t = build_split_ctx_seq("test", test_init, test_m, has_test)
    print(f"Extracted val={seq_v.shape} & test={seq_t.shape} trajectories in {time.time()-t0:.1f}s", flush=True)

    # Extract 122k random train trajectories (Pool 0 + 2 extra aug pools for 3x training data!)
    m_all = np.load(f"{NN}/train/m.npy")
    ts_all = np.load(f"{NN}/train/timestamp.npy").astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    item_all = np.load(f"{NN}/train/item_id.npy", mmap_mode="r")
    cat_all = np.load(f"{NN}/train/category_id.npy", mmap_mode="r")
    f4_all = raw_column("train", "f4")
    f5_all = raw_column("train", "f5")

    rng = np.random.default_rng(0)
    rows_l, ts_l, obs_l = [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows_l.append(np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds]))
        m = m_all[feeds]
        ts_l.append(np.repeat(ts_all[feeds], m))
        obs_l.append(np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m))
    q_rows = np.concatenate(rows_l)
    q_ts = np.concatenate(ts_l)
    q_obs = np.concatenate(obs_l)
    q_item = np.asarray(item_all[q_rows])
    q_f5 = f5_all[q_rows]
    q_f4 = np.asarray(f4_all[q_rows], dtype=np.float32)
    q_cat = np.asarray(cat_all[q_rows], dtype=np.int64)
    t_min_day = (q_ts.min() // DAY) * DAY
    q_win = (q_ts - t_min_day) // (4 * DAY)

    tr_ctx = build_context(
        q_ts, q_cat,
        np.asarray(np.load(f"{NN}/train/st_ic.npy", mmap_mode="r")[q_rows]),
        np.asarray(np.load(f"{NN}/train/st_ip.npy", mmap_mode="r")[q_rows]),
        np.asarray(np.load(f"{NN}/train/pq_u.npy", mmap_mode="r")[q_rows]),
        np.asarray(np.load(f"{NN}/train/pq_t1.npy", mmap_mode="r")[q_rows]),
        np.asarray(np.load(f"{NN}/train/pq_tx.npy", mmap_mode="r")[q_rows]),
        tr_raw_init, tr_sizes,
    )
    tr_ctx_num = np.column_stack([
        tr_ctx[:, :-1], np.asarray(tr_x_old[:, 21], dtype=np.float32), q_f4, q_f5,
        (q_f5 == 0).astype(np.float32), (np.abs(q_f5 - 1/62) < 1e-5).astype(np.float32), (np.abs(q_f5 - 61/62) < 1e-5).astype(np.float32),
    ]).astype(np.float32)

    sel_tr = np.flatnonzero(has_tr)
    seq_tr, slen_tr = run_extract(lib, sel_tr, q_win, q_item, q_ts, q_f5, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], phi_knots, 32, a.threads)
    print(f"Extracted train has_obs trajectories: {seq_tr.shape} in {time.time()-t0:.1f}s", flush=True)

    # Standardize ctx_num cleanly
    mu_c = np.nanmean(tr_ctx_num[sel_tr], axis=0).astype(np.float32)
    sd_c = np.maximum(np.nanstd(tr_ctx_num[sel_tr], axis=0), 1e-4).astype(np.float32)
    def norm_c(x):
        return np.clip(np.nan_to_num((x - mu_c) / sd_c, nan=0.0), -8.0, 8.0)

    c_tr = norm_c(tr_ctx_num[sel_tr])
    c_va = norm_c(ctx_v)
    c_te = norm_c(ctx_t)
    y_sel = tr_y[sel_tr].astype(np.float32)
    init_sel = tr_raw_init[sel_tr].astype(np.float32)
    win_sel = tr_win[sel_tr]
    cat_sel = q_cat[sel_tr]

    def train_one(tr_mask, seed):
        torch.manual_seed(seed)
        mdl = F5TrajTransformer(n_ctx=c_tr.shape[1], d=a.d, heads=4, layers=a.layers, dropout=0.12).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.02)
        idx = np.flatnonzero(tr_mask)
        steps_ep = (len(idx) + a.bs - 1) // a.bs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_ep * a.epochs)
        rng_l = np.random.default_rng(seed)
        mdl.train()
        for ep in range(a.epochs):
            perm = rng_l.permutation(idx)
            for s in range(0, len(perm), a.bs):
                bi = perm[s : s + a.bs]
                sq = torch.from_numpy(seq_tr[bi]).to(dev)
                sl = torch.from_numpy(slen_tr[bi]).to(dev)
                cn = torch.from_numpy(c_tr[bi]).to(dev)
                ct = torch.from_numpy(cat_sel[bi]).to(dev)
                yb = torch.from_numpy(y_sel[bi]).to(dev)
                ib = torch.from_numpy(init_sel[bi]).to(dev)
                # Random future-token dropout (p=0.15) calibrates exact no-future baseline for Pure Future Isolation!
                df_mask = torch.rand(len(bi), device=dev) < 0.15
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    delta = mdl(sq, sl, cn, ct, drop_future_mask=df_mask)
                loss = F.binary_cross_entropy_with_logits(ib + delta.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                sched.step()
        return mdl

    @torch.inference_mode()
    def pred_one(mdl, sq_a, sl_a, cn_a, ct_a):
        """Pure Future Isolation: mdl(full_seq) - mdl(past_only_seq) -> 0 non-future main-effect drift!"""
        mdl.eval()
        out = np.empty(len(sq_a), np.float32)
        for s in range(0, len(sq_a), 4096):
            sq = torch.from_numpy(sq_a[s : s + 4096]).to(dev)
            sl = torch.from_numpy(sl_a[s : s + 4096]).to(dev)
            cn = torch.from_numpy(cn_a[s : s + 4096]).to(dev)
            ct = torch.from_numpy(ct_a[s : s + 4096]).to(dev)
            all_true = torch.ones(len(sq), dtype=torch.bool, device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                d_full = mdl(sq, sl, cn, ct, drop_future_mask=None)
                d_null = mdl(sq, sl, cn, ct, drop_future_mask=all_true)
                out[s : s + 4096] = (d_full - d_null).float().cpu().numpy()
        return out

    # 4-window OOF + 2-seed full val/test!
    oof = np.zeros(len(tr_y), np.float32)
    vp = np.zeros(len(val_y), np.float32)
    tp = np.zeros(len(test_init), np.float32)
    for w in np.unique(win_sel):
        m_tr, m_te = (win_sel != w), (win_sel == w)
        mdl = train_one(m_tr, a.seed + int(w))
        oof[sel_tr[m_te]] = pred_one(mdl, seq_tr[m_te], slen_tr[m_te], c_tr[m_te], cat_sel[m_te])
        print(f"  Window {w} done in {time.time()-t0:.0f}s", flush=True)

    for sd in (a.seed + 100, a.seed + 200):
        mfull = train_one(np.ones(len(sel_tr), bool), sd)
        vp[sel_v] += pred_one(mfull, seq_v, slen_v, c_va, cat_v) / 2.0
        tp[sel_t] += pred_one(mfull, seq_t, slen_t, c_te, cat_t) / 2.0

    # Audit on 4-win CV + val + PUB_obs/PRIV_obs!
    ll_obs = float(np.mean((np.logaddexp(0, tr_raw_init + oof) - tr_y * (tr_raw_init + oof))[has_tr]))
    nd_tr = float(ndcg_by_group(tr_y, tr_raw_init + oof, tr_sizes, (None,))["ndcg"].mean())
    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    fit_v, tune_v, late_v = splits()
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    nd_v = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.98 * vp + 1e3 * hits_v - 3.0 * neg_v, val_m, (None,))["ndcg"]
    print(f"\nF5_TRAJ_NN PURE | 4win={nd_tr:.6f} OBS_ll={ll_obs:.6f} | val={nd_v.mean():.6f} (fit={nd_v[fit_v].mean():.5f} tune={nd_v[tune_v].mean():.5f} late={nd_v[late_v].mean():.5f}) | PUB_obs={tp[pub_r&has_test].mean():+.4f} PRIV_obs={tp[(~pub_r)&has_test].mean():+.4f}", flush=True)
    np.save(a.out / "oof_traj_nn.npy", oof)
    np.save(a.out / "val_traj_nn.npy", vp)
    np.save(a.out / "test_traj_nn.npy", tp)
    print(f"Saved F5 Trajectory Transformer to {a.out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
