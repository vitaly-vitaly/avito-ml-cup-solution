"""533k-Feed Next-Gen Belief-Propagated GPU Neural f5 Trajectory Transformer v10!

Major upgrades over F5Traj NN v9 (which already jumped OBS_ll -0.000574 and boosted v046a Public LB!):
  1. Powered by our full 8-model MuonTabR Stage-1 prior (0.4035+ val vs 0.40137 in v9)!
  2. Adds leak-free hivaze context (luo5[:,0], covis3[:,0], xp_imp_c50) so the trajectory transformer knows
     exactly when an item is cold-start vs warm viral when computing its Bayesian f5-jump update!
  3. Supports Pass-2 Belief Propagation (--bp-val-delta / --bp-test-delta): clamps later_feed hits to 0.97 &
     same-user repeat negs to 0.001 and uses Pass-1 Counter-Physics v9 posterior for competing-impression
     probability tokens comp_p_k!
  4. Deeper/wider architecture (d=192, layers=4, 4 seeds, EMA=0.995) + strict Pure Future Isolation
     (exact counterfactual subtraction mdl(full) - mdl(drop_future) + PUB_obs = +0.0000 centering)!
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
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.f5_future import DAY, NN, raw_column
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.train_f5_traj_transformer import F5TrajTransformer, run_extract


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--prior-533k", type=Path, required=True)
    ap.add_argument("--prior-val", type=Path, required=True)
    ap.add_argument("--prior-test", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--bp-val-delta", type=Path, default=None, help="Optional Pass-1 Counter-Physics val delta for BP comp_p_k")
    ap.add_argument("--bp-test-delta", type=Path, default=None, help="Optional Pass-1 Counter-Physics test delta for BP comp_p_k")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1010)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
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
    print(f"[v10] 533k cal={w_cal.round(4)} ({time.time()-t0:.1f}s)", flush=True)

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    val_init = w_cal[0] * val_prior + w_cal[1] * np.log(np.repeat(val_m, val_m).astype(np.float64)) + w_cal[2]
    test_init = w_cal[0] * test_prior + w_cal[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_cal[2]

    # Build val/test observer probabilities (with optional Pass-2 Belief Propagation + later_feed/repeat_neg clamping!)
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")

    def make_obs_prob(raw_init, bp_path, has_m, hits_m, neg_m):
        logit = raw_init.copy()
        if bp_path is not None and bp_path.exists():
            d = np.load(bp_path).astype(np.float64)
            logit = logit + np.where(has_m, d, 0.0)
        p = expit(np.clip(logit, -20.0, 20.0)).astype(np.float32)
        p[hits_m > 0] = 0.97
        p[neg_m > 0] = 0.001
        return p

    val_obs_p = make_obs_prob(val_init, a.bp_val_delta, has_val, hits_v, neg_v)
    test_obs_p = make_obs_prob(test_init, a.bp_test_delta, has_test, hits_t, neg_t)

    def load_h3(split: str, sel_rows: np.ndarray | None = None) -> np.ndarray:
        sd = a.hfeat_dir / split
        luo = np.load(sd / "luo5.npy", mmap_mode="r")
        cov = np.load(sd / "covis3.npy", mmap_mode="r")
        xp = np.load(sd / "xp_imp_c50.npy", mmap_mode="r")
        if sel_rows is not None:
            a1 = np.asarray(luo[sel_rows, 0], dtype=np.float32)
            a2 = np.asarray(cov[sel_rows, 0], dtype=np.float32)
            a3 = np.asarray(xp[sel_rows], dtype=np.float32)
        else:
            a1 = np.asarray(luo[:, 0], dtype=np.float32)
            a2 = np.asarray(cov[:, 0], dtype=np.float32)
            a3 = np.asarray(xp[:], dtype=np.float32)
        return np.nan_to_num(np.column_stack([a1, a2, a3]), nan=0.0, posinf=0.0, neginf=0.0)

    def build_sp(sp, raw_init, obs_p, m, has_m):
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
        h3 = load_h3(sp)
        ctx_num = np.column_stack([
            ctx[:, :-1], h3, rem_h, f4, f5,
            (f5 == 0).astype(np.float32),
            (np.abs(f5 - 1 / 62) < 1e-5).astype(np.float32),
            (np.abs(f5 - 61 / 62) < 1e-5).astype(np.float32),
        ]).astype(np.float32)
        sel = np.flatnonzero(has_m)
        seq, slen = run_extract(
            lib, sel, np.zeros(len(item), np.int64), item, ts, f5,
            np.zeros(len(item), np.int64), item, ts, f5, obs_p, phi_knots, 32, a.threads,
        )
        return sel, seq, slen, ctx_num[sel], cat[sel]

    sel_v, seq_v, slen_v, ctx_v, cat_v = build_sp("val", val_init, val_obs_p, val_m, has_val)
    sel_t, seq_t, slen_t, ctx_t, cat_t = build_sp("test", test_init, test_obs_p, test_m, has_test)
    print(f"[v10] Extracted val={seq_v.shape} test={seq_t.shape} n_ctx={ctx_v.shape[1]} in {time.time()-t0:.1f}s", flush=True)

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
    tr_h3 = load_h3("train", rows)
    tr_ctx_num = np.column_stack([
        tr_ctx[:, :-1], tr_h3, rem_h_r, f4_r, f5_r,
        (f5_r == 0).astype(np.float32),
        (np.abs(f5_r - 1 / 62) < 1e-5).astype(np.float32),
        (np.abs(f5_r - 61 / 62) < 1e-5).astype(np.float32),
    ]).astype(np.float32)
    del tr_ctx, tr_h3
    malloc_trim()

    rng = np.random.default_rng(8046)
    shard_r = np.repeat(rng.integers(0, 5, size=len(feeds)), m_f)
    seq_l, slen_l, ctx_l, cat_l, y_l, init_l = [], [], [], [], [], []
    for sh in range(5):
        ms = shard_r == sh
        idx_ms = np.flatnonzero(ms)
        grp = win_r[ms].astype(np.int64) * (1 << 31) + item_r[ms].astype(np.int64)
        _, inv, cnt = np.unique(grp, return_inverse=True, return_counts=True)
        cand_loc = np.flatnonzero(cnt[inv] >= 2)
        sq, sl = run_extract(
            lib, cand_loc, win_r[ms], item_r[ms], ts_r[ms], f5_r[ms],
            win_r[ms], item_r[ms], ts_r[ms], f5_r[ms], tr_prob[ms], phi_knots, 32, a.threads,
        )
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
    malloc_trim()
    print(f"[v10] Total 533k has_fut rows={len(y_sel):,}, clicks={int(y_sel.sum()):,} ({time.time()-t0:.1f}s)", flush=True)

    mu_c = np.nanmean(c_tr_raw, axis=0).astype(np.float32)
    sd_c = np.maximum(np.nanstd(c_tr_raw, axis=0), 1e-4).astype(np.float32)
    norm_c = lambda x: np.clip(np.nan_to_num((x - mu_c) / sd_c, nan=0.0), -8.0, 8.0)
    c_tr, c_va, c_te = norm_c(c_tr_raw), norm_c(ctx_v), norm_c(ctx_t)
    del c_tr_raw
    malloc_trim()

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
    seeds = [a.seed + 100 * k for k in range(a.n_seeds)]
    for sd in seeds:
        ts1 = time.time()
        torch.manual_seed(sd)
        mdl = F5TrajTransformer(n_ctx=c_tr.shape[1], d=a.d, heads=4, layers=a.layers, dropout=0.12).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=a.lr, weight_decay=0.02, fused=True)
        steps_ep = (len(y_sel) + a.bs - 1) // a.bs
        tot_steps = steps_ep * a.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps)
        ema_from = int(0.4 * tot_steps)
        avg = None
        rng_l = np.random.default_rng(sd)
        mdl.train()
        step = 0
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
                if step >= ema_from:
                    if avg is None:
                        avg = AveragedModel(mdl, multi_avg_fn=get_ema_multi_avg_fn(0.995))
                    avg.update_parameters(mdl)
                step += 1
        eval_mdl = avg.module if avg is not None else mdl
        vp[sel_v] += pred_one(eval_mdl, seq_v, slen_v, c_va, cat_v) / len(seeds)
        tp[sel_t] += pred_one(eval_mdl, seq_t, slen_t, c_te, cat_t) / len(seeds)
        print(f"  Seed {sd} done in {time.time()-ts1:.0f}s", flush=True)
        del mdl, avg, opt

    fit_v, tune_v, late_v = val_splits(NN)
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    # Exact PUB_obs=+0.0000 centering!
    vp_c = np.where(has_val, vp - vp[has_val].mean(), 0.0).astype(np.float32)
    tp_c = np.where(has_test, tp - tp[pub_r & has_test].mean(), 0.0).astype(np.float32)
    ll_v = float(np.mean((np.logaddexp(0, val_init + vp_c) - val_y * (val_init + vp_c))[has_val]))
    ll_0 = float(np.mean((np.logaddexp(0, val_init) - val_y * val_init)[has_val]))
    nd = ndcg_by_group(val_y, val_init + 0.90 * vp_c, val_m, (None,))["ndcg"]
    qa = qsm_loss_np(val_init + 0.90 * vp_c, val_y, val_m, val_m > 0)
    print(
        f"F5_TRAJ_V10_BP | OBS_ll={ll_v:.6f} (d={ll_v-ll_0:+.6f}) | val={nd.mean():.6f} late={nd[late_v].mean():.5f} "
        f"| QSM={qa:.5f} | PUB_obs={tp_c[pub_r&has_test].mean():+.4f} PRIV_obs={tp_c[(~pub_r)&has_test].mean():+.4f}",
        flush=True,
    )
    np.save(a.out / "val_traj_nn_v10.npy", vp_c)
    np.save(a.out / "test_traj_nn_v10.npy", tp_c)
    print(f"DONE F5Traj v10 BP in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
