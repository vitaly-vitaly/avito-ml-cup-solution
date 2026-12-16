"""533k-Feed Next-Gen GPU Neural f5 Trajectory Transformer v9 (4.4x more clicks + Next-Gen Stage-1 Prior!):
Upgrades F5TrajTransformer from 122k (L6 prior) -> ALL 533,841 randomized train feeds (5 disjoint test-density shards,
Next-Gen Stage-1 prior for sharper competing-feed attribution & cleaner residual init_score!) with exact Pure Future Isolation!
"""

import argparse
import ctypes
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.f5_future import DAY, NN, raw_column
from tools.train_f5_traj_transformer import F5TrajTransformer, run_extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--prior-533k", type=Path, required=True)
    ap.add_argument("--prior-val", type=Path, required=True)
    ap.add_argument("--prior-test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=909)
    ap.add_argument("--device", default="cuda")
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
    has_val = ~np.isnan(np.load(cache / "val_x.npy", mmap_mode="r")[:, 0])
    has_test = ~np.isnan(np.load(cache / "test_x.npy", mmap_mode="r")[:, 0])

    feeds = np.load(a.feeds_533k)
    s_raw = np.load(a.prior_533k).astype(np.float64)
    val_prior = np.load(a.prior_val).astype(np.float64)
    test_prior = np.load(a.prior_test).astype(np.float64)

    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_f, ts_f = m_all[feeds], ts_all[feeds]
    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    m_r = np.repeat(m_f, m_f).astype(np.float64)
    ts_r = np.repeat(ts_f, m_f)

    y_r = np.asarray(load_tr("target")[rows], dtype=np.float32)
    item_r = np.asarray(load_tr("item_id")[rows])
    cat_r = np.asarray(load_tr("category_id")[rows], dtype=np.int64)
    f4_r = raw_column("train", "f4")[rows]
    f5_r = raw_column("train", "f5")[rows]

    Xc = np.column_stack([s_raw, np.log(m_r), np.ones(len(rows))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)), [1.0, 0.0, 0.0], method="BFGS").x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20, 20)).astype(np.float32)

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    val_init = w_cal[0] * val_prior + w_cal[1] * np.log(np.repeat(val_m, val_m).astype(np.float64)) + w_cal[2]
    test_init = w_cal[0] * test_prior + w_cal[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_cal[2]

    def build_sp(sp, raw_init, m, has_m):
        ts = np.repeat(np.load(f"{NN}/{sp}/timestamp.npy").astype(np.int64), m)
        item = np.load(f"{NN}/{sp}/item_id.npy")
        cat = np.load(f"{NN}/{sp}/category_id.npy").astype(np.int64)
        f5, f4 = raw_column(sp, "f5"), raw_column(sp, "f4")
        rem_h = np.asarray(np.load(cache / f"{sp}_x.npy", mmap_mode="r")[:, 21], dtype=np.float32)
        ctx = build_context(
            ts, cat, np.load(f"{NN}/{sp}/st_ic.npy"), np.load(f"{NN}/{sp}/st_ip.npy"),
            np.load(f"{NN}/{sp}/pq_u.npy"), np.load(f"{NN}/{sp}/pq_t1.npy"), np.load(f"{NN}/{sp}/pq_tx.npy"),
            raw_init, m,
        )
        ctx_num = np.column_stack([ctx[:, :-1], rem_h, f4, f5, (f5 == 0).astype(np.float32), (np.abs(f5 - 1/62) < 1e-5).astype(np.float32), (np.abs(f5 - 61/62) < 1e-5).astype(np.float32)]).astype(np.float32)
        sel = np.flatnonzero(has_m)
        seq, slen = run_extract(lib, sel, np.zeros(len(item), np.int64), item, ts, f5, np.zeros(len(item), np.int64), item, ts, f5, expit(np.clip(raw_init, -20, 20)).astype(np.float32), phi_knots, 32, a.threads)
        return sel, seq, slen, ctx_num[sel], cat[sel]

    sel_v, seq_v, slen_v, ctx_v, cat_v = build_sp("val", val_init, val_m, has_val)
    sel_t, seq_t, slen_t, ctx_t, cat_t = build_sp("test", test_init, test_m, has_test)
    print(f"Extracted val={seq_v.shape} test={seq_t.shape} in {time.time()-t0:.1f}s", flush=True)

    # Extract 533k train trajectories across 5 disjoint test-density shards (only rows with >=1 future obs!)
    t_min_day = (ts_r.min() // DAY) * DAY
    win_f = (ts_f - t_min_day) // (4 * DAY)
    win_r = np.repeat(win_f, m_f)
    w_end = np.zeros(win_f.max() + 1, np.int64)
    np.maximum.at(w_end, win_f, ts_f)
    rem_h_r = ((w_end[win_r] - ts_r) / 3600.0).astype(np.float32)

    tr_ctx = build_context(
        ts_r, cat_r,
        np.asarray(load_tr("st_ic")[rows]), np.asarray(load_tr("st_ip")[rows]),
        np.asarray(load_tr("pq_u")[rows]), np.asarray(load_tr("pq_t1")[rows]), np.asarray(load_tr("pq_tx")[rows]),
        tr_init, m_f,
    )
    tr_ctx_num = np.column_stack([
        tr_ctx[:, :-1], rem_h_r, f4_r, f5_r,
        (f5_r == 0).astype(np.float32), (np.abs(f5_r - 1/62) < 1e-5).astype(np.float32), (np.abs(f5_r - 61/62) < 1e-5).astype(np.float32),
    ]).astype(np.float32)
    del tr_ctx

    rng = np.random.default_rng(7044)
    shard_r = np.repeat(rng.integers(0, 5, size=len(feeds)), m_f)
    seq_l, slen_l, ctx_l, cat_l, y_l, init_l = [], [], [], [], [], []
    for sh in range(5):
        ms = shard_r == sh
        idx_ms = np.flatnonzero(ms)
        # Keep rows that have a future obs in same shard: check via extracted sequence (any token with is_fut > 0.5)!
        # Fast pre-filter: items appearing >=2 times in (win, shard)
        grp = win_r[ms].astype(np.int64) * (1 << 31) + item_r[ms].astype(np.int64)
        _, inv, cnt = np.unique(grp, return_inverse=True, return_counts=True)
        cand_loc = np.flatnonzero(cnt[inv] >= 2)
        sq, sl = run_extract(lib, cand_loc, win_r[ms], item_r[ms], ts_r[ms], f5_r[ms], win_r[ms], item_r[ms], ts_r[ms], f5_r[ms], tr_prob[ms], phi_knots, 32, a.threads)
        has_fut = (sq[:, :, 2] > 0.5).any(axis=1)
        keep_loc = cand_loc[has_fut]
        keep_g = idx_ms[keep_loc]
        seq_l.append(sq[has_fut]); slen_l.append(sl[has_fut])
        ctx_l.append(tr_ctx_num[keep_g]); cat_l.append(cat_r[keep_g])
        y_l.append(y_r[keep_g]); init_l.append(tr_init[keep_g].astype(np.float32))
        print(f"  Shard {sh}/5: has_fut={has_fut.sum():,} ({time.time()-t0:.1f}s)", flush=True)

    seq_tr = np.concatenate(seq_l, axis=0)
    slen_tr = np.concatenate(slen_l, axis=0)
    c_tr_raw = np.concatenate(ctx_l, axis=0)
    cat_sel = np.concatenate(cat_l, axis=0)
    y_sel = np.concatenate(y_l, axis=0)
    init_sel = np.concatenate(init_l, axis=0)
    del seq_l, slen_l, ctx_l, cat_l, y_l, init_l, tr_ctx_num
    del feeds, s_raw, m_all, ts_all, co_all, m_f, ts_f, rows, m_r, ts_r
    del y_r, item_r, cat_r, f4_r, f5_r, Xc, tr_init, tr_prob, win_f, win_r, rem_h_r, shard_r
    import gc
    gc.collect()
    print(f"Total 533k F5Traj v9 has_fut rows={len(y_sel):,}, clicks={int(y_sel.sum()):,} ({time.time()-t0:.1f}s)", flush=True)

    mu_c = np.nanmean(c_tr_raw, axis=0).astype(np.float32)
    sd_c = np.maximum(np.nanstd(c_tr_raw, axis=0), 1e-4).astype(np.float32)
    norm_c = lambda x: np.clip(np.nan_to_num((x - mu_c) / sd_c, nan=0.0), -8.0, 8.0)
    c_tr, c_va, c_te = norm_c(c_tr_raw), norm_c(ctx_v), norm_c(ctx_t)
    del c_tr_raw

    @torch.inference_mode()
    def pred_one(mdl, sq_a, sl_a, cn_a, ct_a):
        mdl.eval()
        out = np.empty(len(sq_a), np.float32)
        for s in range(0, len(sq_a), 4096):
            sq = torch.from_numpy(sq_a[s : s + 4096]).to(dev)
            sl = torch.from_numpy(sl_a[s : s + 4096]).to(dev)
            cn = torch.from_numpy(cn_a[s : s + 4096]).to(dev)
            ct = torch.from_numpy(ct_a[s : s + 4096]).to(dev)
            all_true = torch.ones(len(sq), dtype=torch.bool, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[s : s + 4096] = (mdl(sq, sl, cn, ct, None) - mdl(sq, sl, cn, ct, all_true)).float().cpu().numpy()
        return out

    vp = np.zeros(len(val_y), np.float32)
    tp = np.zeros(len(test_init), np.float32)
    seeds = (a.seed, a.seed + 100, a.seed + 200)
    for sd in seeds:
        ts1 = time.time()
        torch.manual_seed(sd)
        mdl = F5TrajTransformer(n_ctx=c_tr.shape[1], d=a.d, heads=4, layers=a.layers, dropout=0.12).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.02, fused=True)
        steps_ep = (len(y_sel) + a.bs - 1) // a.bs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_ep * a.epochs)
        rng_l = np.random.default_rng(sd)
        mdl.train()
        for ep in range(a.epochs):
            perm = rng_l.permutation(len(y_sel))
            for s in range(0, len(perm), a.bs):
                bi = perm[s : s + a.bs]
                sq = torch.from_numpy(seq_tr[bi]).to(dev)
                sl = torch.from_numpy(slen_tr[bi]).to(dev)
                cn = torch.from_numpy(c_tr[bi]).to(dev)
                ct = torch.from_numpy(cat_sel[bi]).to(dev)
                yb = torch.from_numpy(y_sel[bi]).to(dev)
                ib = torch.from_numpy(init_sel[bi]).to(dev)
                df_mask = torch.rand(len(bi), device=dev) < 0.15
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    delta = mdl(sq, sl, cn, ct, drop_future_mask=df_mask)
                loss = F.binary_cross_entropy_with_logits(ib + delta.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                sched.step()
        vp[sel_v] += pred_one(mdl, seq_v, slen_v, c_va, cat_v) / len(seeds)
        tp[sel_t] += pred_one(mdl, seq_t, slen_t, c_te, cat_t) / len(seeds)
        print(f"  Seed {sd} done in {time.time()-ts1:.0f}s", flush=True)

    fit_v, tune_v, late_v = val_splits(NN)
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    ll_v = float(np.mean((np.logaddexp(0, val_init + vp) - val_y * (val_init + vp))[has_val]))
    ll_0 = float(np.mean((np.logaddexp(0, val_init) - val_y * val_init)[has_val]))
    nd = ndcg_by_group(val_y, val_init + 0.90 * vp, val_m, (None,))["ndcg"]
    print(f"F5_TRAJ_V9_533K | OBS_ll={ll_v:.6f} (d={ll_v-ll_0:+.6f}) | val={nd.mean():.6f} late={nd[late_v].mean():.5f} | PUB_obs={tp[pub_r&has_test].mean():+.4f} PRIV_obs={tp[(~pub_r)&has_test].mean():+.4f}", flush=True)
    np.save(a.out / "val_traj_nn_v9.npy", vp)
    np.save(a.out / "test_traj_nn_v9.npy", tp)
    print(f"DONE F5Traj v9 (533k Next-Gen) in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
