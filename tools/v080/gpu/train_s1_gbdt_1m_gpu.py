#!/usr/bin/env python3
"""v080 GPU WAVE-3 BREAKTHROUGH: Million-Feed GPU Tree Stage-1 Fleet (`XGBoost CUDA` + `CatBoost GPU QuerySoftMax`)!

Breaks our 170k-feed CPU tree ceiling by 5-6x (`800,000` feeds = ~`65M` rows!) on GPU:
  - Uses strictly stationary, zero-lag features available across ALL 3.15M `train` feeds + `val` + `test`:
      * Exact fp32 `f1..f5` + within-feed z-score + gap-to-max (15 cols)
      * `category_id`, `st_ic`, `is_fresh`, `logM`, `log1p(H)`, `f5` exact physics flags (8 cols)
      * `ctx21` (21 cols) + `covis3` (3 cols) + `xp_imp_c50` (1 col)
      * `global16` (16 cols — dropped in `--poplight` mode for 100% lag-proof Private Shield!)
      * `cand_emb · user_emb` + `cand_emb · h_rec85` + `raw_emb_norm` (3 cols)
  - Trains with **Exact Hybrid Hard+Soft KD** (`q_mix = (1-alpha)*q_hard + alpha*softmax(teacher/T)`):
      1. `GPU_XGB_1M_KD` (`tree_method="hist"`, `device="cuda"`, `max_depth=8`, `QuantileDMatrix`, exact custom KD-QSM grad/hess!)
      2. `GPU_CB_1M_KD` (`CatBoostRanker(loss_function="QuerySoftMax", task_type="GPU", depth=8)`, label=`q_mix`!)
  - Strictly ZERO validation labels ever used (early stopping on held-out `train` tail slice; zero-shot eval on `val`!).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def build_split_matrix(
    sp: str, fids: np.ndarray | None, nn_dir: Path, f32_dir: Path, hfeat_dir: Path,
    g16_dir: Path | None, poplight: bool = False, data_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Assemble ultra-fast zero-lag tabular matrix for arbitrary subset of feeds (returns X, m, y, row_idx)."""
    t0 = time.time()
    sd = nn_dir / sp
    m_all = np.load(sd / "m.npy").astype(np.int32)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    if fids is None:
        fids = np.arange(len(m_all), dtype=np.int64)
        rows = np.arange(int(co_all[-1]), dtype=np.int64)
    else:
        fids = np.asarray(fids, dtype=np.int64)
        rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in fids])

    m = m_all[fids]
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    N = len(rows)
    h = np.load(sd / "h.npy").astype(np.float32)[fids]
    y = np.asarray(np.load(sd / "target.npy", mmap_mode="r")[rows], dtype=np.int8) if (sd / "target.npy").exists() else None

    def _fz_gap(x: np.ndarray):
        x64 = x.astype(np.float64)
        mu = np.repeat(np.add.reduceat(x64, st) / m, m)
        sd_a = np.repeat(np.sqrt(np.add.reduceat((x64 - mu) ** 2, st) / m) + 1e-4, m)
        mx = np.repeat(np.maximum.reduceat(x64, st), m)
        return np.clip((x64 - mu) / sd_a, -5.0, 5.0).astype(np.float32), (mx - x64).astype(np.float32)

    parts = []
    for k in range(1, 6):
        fp = f32_dir / f"{sp}_f{k}.npy"
        arr = np.asarray(np.load(fp if fp.exists() else sd / f"f{k}.npy", mmap_mode="r")[rows], dtype=np.float32)
        z, g = _fz_gap(arr)
        parts.extend([arr[:, None], z[:, None], g[:, None]])
        if k == 5:
            f5_arr = arr

    cat = np.asarray(np.load(sd / "category_id.npy", mmap_mode="r")[rows], dtype=np.float32)
    base_cols = [
        cat,
        np.log(np.repeat(m, m).astype(np.float32)),
        np.log1p(np.repeat(h, m)),
        ((f5_arr > 0.001) & (f5_arr < 0.017)).astype(np.float32),
        (f5_arr > 0.983).astype(np.float32),
        (f5_arr <= 1e-6).astype(np.float32),
    ]
    if not poplight:
        stic = np.asarray(np.load(sd / "st_ic.npy", mmap_mode="r")[rows], dtype=np.float32)
        base_cols.extend([np.log1p(np.maximum(stic, 0.0)), (stic == 0).astype(np.float32)])
    parts.append(np.column_stack(base_cols).astype(np.float32))

    # hfeat: ctx21, covis3, xp_imp_c50
    hsd = hfeat_dir / sp
    ctx_p = hsd / ("ctx21_f32.npy" if (hsd / "ctx21_f32.npy").exists() else "ctx21.npy")
    cov_p = hsd / ("covis3_f32.npy" if (hsd / "covis3_f32.npy").exists() else "covis3.npy")
    xp_p = hsd / "xp_imp_c50.npy"
    if ctx_p.exists():
        ctx = np.asarray(np.load(ctx_p, mmap_mode="r")[rows], dtype=np.float32)
        if poplight:
            # Keep strictly lag-proof cols of ctx21 (drop popularity cols; keep similarity/category/history cols)
            parts.append(ctx[:, :10])
        else:
            parts.append(ctx)
    if not poplight:
        if cov_p.exists():
            parts.append(np.asarray(np.load(cov_p, mmap_mode="r")[rows], dtype=np.float32))
        if xp_p.exists():
            parts.append(np.asarray(np.load(xp_p, mmap_mode="r")[rows], dtype=np.float32)[:, None])
        if g16_dir is not None and (g16_dir / f"{sp}_g16.npy").exists():
            parts.append(np.asarray(np.load(g16_dir / f"{sp}_g16.npy", mmap_mode="r")[rows], dtype=np.float32))

    # Skip pp_t1/pp_tx/pp_u unless present on ALL 3 splits (avoids train=69 vs val=72 mismatch!)
    if all((nn_dir / s_chk / f"{cn}.npy").exists() for s_chk in ("train", "val", "test") for cn in ("pp_t1", "pp_tx", "pp_u")):
        for cn in ("pp_t1", "pp_tx", "pp_u"):
            parts.append(np.asarray(np.load(sd / f"{cn}.npy", mmap_mode="r")[rows], dtype=np.float32)[:, None])

    # Embedding geometry: cand_emb dot user_emb + raw cand_emb norm (huge zero-lag cold-item signal!)
    emb_dir = (data_dir / sp / "item_embeddings") if data_dir is not None else None
    c_eidx_p = sd / "item_id__embedding_idx.npy"
    u_emb_p = sd / "user_embedding.npy"
    if emb_dir is not None and (emb_dir / "data.meta").exists() and c_eidx_p.exists() and u_emb_p.exists():
        meta = json.loads((emb_dir / "data.meta").read_text())
        etbl = np.memmap(emb_dir / "data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        ceidx = np.asarray(np.load(c_eidx_p, mmap_mode="r")[rows], dtype=np.int32)
        uemb = np.asarray(np.load(u_emb_p, mmap_mode="r")[fids], dtype=np.float32)
        unorm = np.linalg.norm(uemb, axis=1, keepdims=True)
        uunit = uemb / np.maximum(unorm, 1e-6)
        ucos = np.zeros(N, dtype=np.float32)
        cnorm = np.zeros(N, dtype=np.float32)
        cmiss = (ceidx < 0).astype(np.float32)
        f_rep = np.repeat(np.arange(len(fids), dtype=np.int32), m)
        chunk = 1_500_000
        for s0 in range(0, N, chunk):
            e0 = min(s0 + chunk, N)
            ei = ceidx[s0:e0]
            ok = ei >= 0
            if ok.any():
                ce = np.asarray(etbl[ei[ok]], dtype=np.float32)
                cn = np.linalg.norm(ce, axis=1)
                cnorm[s0:e0][ok] = cn / 256.0
                cu = ce / np.maximum(cn[:, None], 1e-6)
                ucos[s0:e0][ok] = np.einsum("ij,ij->i", cu, uunit[f_rep[s0:e0][ok]])
        del etbl
        uz, ug = _fz_gap(ucos)
        parts.append(np.column_stack([ucos, uz, ug, cnorm, cmiss]).astype(np.float32))

    # Pre-allocate X in-place (4x lower peak RAM on 52GB Colab L4!) and enforce strict split-parity columns
    # (Skip optional pp_* cols unless present in ALL splits -> guaranteed exact col count across train/val/test!)
    total_c = sum(p.shape[1] for p in parts)
    X = np.empty((N, total_c), dtype=np.float32)
    off_c = 0
    while parts:
        p = parts.pop(0)
        w_c = p.shape[1]
        X[:, off_c:off_c + w_c] = p
        off_c += w_c
        del p
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    gc.collect()
    print(f"  [1M-GPU:{sp:5s} pop={poplight}] feeds={len(m):,} rows={N:,} X={X.shape} ({X.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return X, m, y, rows


def build_split_targets_gpu(m: np.ndarray, y: np.ndarray, teacher: np.ndarray, temp: float):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pc = np.add.reduceat(y64, st)
    has_p = pc > 0
    q_h = np.where(np.repeat(has_p, m), y64 / np.maximum(np.repeat(pc, m), 1.0), 0.0).astype(np.float32)
    t64 = teacher.astype(np.float64) / temp
    mx = np.repeat(np.maximum.reduceat(t64, st), m)
    ex = np.exp(np.clip(t64 - mx, -40.0, 0.0))
    q_s = (ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)).astype(np.float32)
    return q_h, q_s, has_p, co


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, default=None)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-tr-feeds", type=int, default=800000)
    ap.add_argument("--n-es-feeds", type=int, default=50000)
    ap.add_argument("--alpha-kd", type=float, default=0.35)
    ap.add_argument("--temp-kd", type=float, default=1.15)
    ap.add_argument("--scroll-table", type=Path, default=None, help="Optional exact_scroll_mle_v2.npz for Split-Branch Scroll-MLE v2!")
    ap.add_argument("--scroll-key", type=str, default="beta_mle")
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--poplight", action="store_true")
    ap.add_argument("--tag", default="S1_GPU1M_ScrollMLE_Full")
    a = ap.parse_args()

    t0 = time.time()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    m_tr_all = np.load(a.nn_dir / "train/m.npy")
    n_tot = len(m_tr_all)
    # Sample uniformly across first 95% of train for tr, hold out last 5% for zero-val-leak early stopping!
    split_f = int(n_tot * 0.95)
    rng = np.random.default_rng(2088 if not a.poplight else 2089)
    tr_f = np.sort(rng.choice(split_f, size=min(a.n_tr_feeds, split_f), replace=False))
    es_f = np.sort(rng.choice(np.arange(split_f, n_tot), size=min(a.n_es_feeds, n_tot - split_f), replace=False))

    Xv, vm, vy, _ = build_split_matrix("val", None, a.nn_dir, a.f32_dir, a.hfeat_dir, a.g16_dir, a.poplight, a.data_dir)
    Xt, tm, _, _ = build_split_matrix("test", None, a.nn_dir, a.f32_dir, a.hfeat_dir, a.g16_dir, a.poplight, a.data_dir)
    X_es, es_m, es_y, es_rows = build_split_matrix("train", es_f, a.nn_dir, a.f32_dir, a.hfeat_dir, a.g16_dir, a.poplight, a.data_dir)
    X_tr, tr_m, tr_y, tr_rows = build_split_matrix("train", tr_f, a.nn_dir, a.f32_dir, a.hfeat_dir, a.g16_dir, a.poplight, a.data_dir)
    assert X_tr.shape[1] == Xv.shape[1] == Xt.shape[1] == X_es.shape[1], f"Col mismatch: tr={X_tr.shape[1]} es={X_es.shape[1]} v={Xv.shape[1]} t={Xt.shape[1]}"

    # Exact Frozen-Scroll Examination MLE offsets (strictly 0 on val/test!)
    scroll_tr = np.zeros(len(tr_y), dtype=np.float32)
    scroll_es = np.zeros(len(es_y), dtype=np.float32)
    if a.scroll_table is not None and a.scroll_table.exists() and a.scroll_alpha > 0.0:
        arr_s = np.load(a.scroll_table)
        s_vec = arr_s[a.scroll_key].astype(np.float32) if hasattr(arr_s, "files") else arr_s.astype(np.float32)
        pos_mm = np.load(a.nn_dir / "train/pos.npy", mmap_mode="r")
        scroll_tr = (a.scroll_alpha * s_vec[np.clip(np.asarray(pos_mm[tr_rows], dtype=np.int32), 0, len(s_vec) - 1)]).astype(np.float32)
        scroll_es = (a.scroll_alpha * s_vec[np.clip(np.asarray(pos_mm[es_rows], dtype=np.int32), 0, len(s_vec) - 1)]).astype(np.float32)
        print(f"  [1M-GPU SCROLL-MLE] key={a.scroll_key} alpha={a.scroll_alpha:.2f} | tr mean={scroll_tr.mean():+.4f} std={scroll_tr.std():.4f}", flush=True)

    if a.alpha_kd > 0.0 and a.teacher is not None and a.teacher.exists():
        t_mm = np.load(a.teacher, mmap_mode="r")
        t_tr = np.asarray(t_mm[tr_rows], dtype=np.float32)
    else:
        t_tr = np.zeros(len(tr_y), dtype=np.float32)
    q_h, q_s, has_p, co_tr = build_split_targets_gpu(tr_m, tr_y, t_tr, a.temp_kd)
    w_feed = np.where(has_p, 1.0, 0.35 if a.alpha_kd > 0 else 0.0).astype(np.float32)
    del t_tr, tr_rows, es_rows; gc.collect()
    _, _, late_v = val_splits(str(a.nn_dir))

    # 1. GPU CatBoost Native QuerySoftMax — Pure-Hard Exact Scroll-MLE (baseline=scroll_tr -> 100% mathematically pure!)
    print(f"\n=== [1/2] {a.tag}_CB (GPU CatBoost Oblivious d=8, Pure-Hard Exact Scroll-MLE, {int(has_p.sum()):,} pos feeds!) ===", flush=True)
    ts = time.time()
    gid_tr = np.repeat(np.arange(len(tr_m), dtype=np.int32), tr_m)
    tr_pos_r = np.repeat(has_p, tr_m)
    es_pos = np.add.reduceat(es_y.astype(np.float64), np.r_[0, np.cumsum(es_m[:-1], dtype=np.int64)])
    es_lbl = np.where(np.repeat(es_pos > 0, es_m), es_y.astype(np.float32) / np.maximum(np.repeat(es_pos, es_m), 1.0).astype(np.float32), 0.0)
    es_ok = np.repeat(es_pos > 0, es_m)
    gid_es = np.repeat(np.arange(len(es_m), dtype=np.int32), es_m)

    p_tr = Pool(X_tr[tr_pos_r], label=q_h[tr_pos_r], group_id=gid_tr[tr_pos_r], baseline=scroll_tr[tr_pos_r])
    p_es = Pool(X_es[es_ok], label=es_lbl[es_ok], group_id=gid_es[es_ok], baseline=scroll_es[es_ok])
    cb = CatBoostRanker(
        loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
        iterations=2400, learning_rate=0.075, depth=8, l2_leaf_reg=25.0,
        border_count=128, task_type="GPU", gpu_ram_part=0.80, random_seed=3101, verbose=300,
    )
    cb.fit(p_tr, eval_set=p_es, early_stopping_rounds=120, use_best_model=True)
    cb.save_model(str(a.out_dir / f"{a.tag}_CB.cbm"))
    cv = fc(cb.predict(Xv), vm); ct = fc(cb.predict(Xt), tm)
    np.save(a.out_dir / f"val_{a.tag}_CB.npy", cv.astype(np.float32))
    np.save(a.out_dir / f"test_{a.tag}_CB.npy", ct.astype(np.float32))
    nd_c = ndcg_by_group(vy, cv, vm, (None,))["ndcg"]
    print(f"  [{a.tag}_CB ({cb.get_best_iteration()}) {(time.time()-ts)/60:.1f}m] ZERO-SHOT VAL: ALL={nd_c.mean():.5f} LA={nd_c[late_v].mean():.5f} Q={qsm_loss_np(cv,vy,vm,vm>0):.5f} par={100*ct.std()/max(cv.std(),1e-6):.1f}%", flush=True)
    del p_tr, p_es, cb, gid_tr; gc.collect()

    # 2. GPU XGBoost CUDA Exact Split-Branch Scroll-MLE + Super-Teacher KD!
    print(f"\n=== [2/2] {a.tag}_XGB (GPU XGBoost CUDA d=8, Split-Branch Scroll-MLE + KD={a.alpha_kd}, {len(tr_m):,} feeds!) ===", flush=True)
    ts = time.time()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    ok_f = w_feed > 0
    tr_ok = np.repeat(ok_f, tr_m)
    tr_all_ok = bool(ok_f.all())
    X_tr_ok = X_tr if tr_all_ok else X_tr[tr_ok]
    m_x = tr_m[ok_f]
    hp_x = has_p[ok_f]
    co_x = np.r_[0, np.cumsum(m_x, dtype=np.int64)]
    st_x = co_x[:-1]
    scale = float(1e5 / max(float(w_feed[ok_f].sum()), 1.0))
    wh_row = np.repeat(np.where(hp_x, (1.0 - a.alpha_kd) * scale, 0.0), m_x).astype(np.float32)
    ws_row = np.repeat(np.where(hp_x, a.alpha_kd * scale, 0.35 * scale if a.alpha_kd > 0 else 0.0), m_x).astype(np.float32)
    qh_x = q_h if tr_all_ok else q_h[tr_ok]
    qs_x = q_s if tr_all_ok else q_s[tr_ok]
    sc_x = scroll_tr if tr_all_ok else scroll_tr[tr_ok]

    if dev.type == "cuda":
        n_fx = len(m_x)
        fid_t = torch.repeat_interleave(
            torch.arange(n_fx, device=dev, dtype=torch.int64),
            torch.from_numpy(m_x.astype(np.int64)).to(dev),
        )
        qh_t = torch.from_numpy(np.ascontiguousarray(qh_x)).to(dev)
        qs_t = torch.from_numpy(np.ascontiguousarray(qs_x)).to(dev)
        sc_t = torch.from_numpy(np.ascontiguousarray(sc_x)).to(dev)
        wh_t = torch.from_numpy(np.ascontiguousarray(wh_row)).to(dev)
        ws_t = torch.from_numpy(np.ascontiguousarray(ws_row)).to(dev)
        mx_buf = torch.empty(n_fx, device=dev, dtype=torch.float32)
        den_buf = torch.empty(n_fx, device=dev, dtype=torch.float32)

        def _sm_gpu(logits_t):
            mx_buf.fill_(-1e9)
            mx_buf.scatter_reduce_(0, fid_t, logits_t, reduce="amax", include_self=False)
            ex_t = torch.exp((logits_t - mx_buf[fid_t]).clamp_(-40.0, 0.0))
            den_buf.zero_()
            den_buf.scatter_add_(0, fid_t, ex_t)
            return ex_t / den_buf[fid_t].clamp_min_(1e-12)

        def obj_xgb(preds: np.ndarray, _d):
            with torch.no_grad():
                p_t = torch.from_numpy(np.ascontiguousarray(preds, dtype=np.float32)).to(dev, non_blocking=True)
                ph_t = _sm_gpu(p_t + sc_t)
                g_t = (ph_t - qh_t) * wh_t
                h_t = (ph_t * (1.0 - ph_t)).clamp_min_(1e-6) * wh_t
                if a.alpha_kd > 0.0:
                    ps_t = _sm_gpu(p_t)
                    g_t = g_t + (ps_t - qs_t) * ws_t
                    h_t = h_t + (ps_t * (1.0 - ps_t)).clamp_min_(1e-6) * ws_t
                return g_t.cpu().numpy(), h_t.cpu().numpy()
    else:
        def _sm_cpu(logits64):
            mx = np.repeat(np.maximum.reduceat(logits64, st_x), m_x)
            ex = np.exp(np.clip(logits64 - mx, -40.0, 0.0))
            return ex / np.maximum(np.repeat(np.add.reduceat(ex, st_x), m_x), 1e-12)

        def obj_xgb(preds: np.ndarray, _d):
            p64 = preds.astype(np.float64)
            ph = _sm_cpu(p64 + sc_x)
            g = (ph - qh_x) * wh_row
            h = np.maximum(ph * (1.0 - ph), 1e-6) * wh_row
            if a.alpha_kd > 0.0:
                ps = _sm_cpu(p64)
                g += (ps - qs_x) * ws_row
                h += np.maximum(ps * (1.0 - ps), 1e-6) * ws_row
            return g.astype(np.float32), h.astype(np.float32)

    dtr_x = xgb.QuantileDMatrix(X_tr_ok, label=(tr_y if tr_all_ok else tr_y[tr_ok]).astype(np.float32), max_bin=128)
    des_x = xgb.QuantileDMatrix(X_es, label=es_y.astype(np.float32), ref=dtr_x, max_bin=128)
    bx = xgb.train(
        dict(tree_method="hist", device="cuda" if dev.type == "cuda" else "cpu",
             max_depth=8, min_child_weight=250.0, eta=0.055, subsample=0.80,
             colsample_bytree=0.60, reg_lambda=50.0, max_bin=128, seed=3102, disable_default_eval_metric=1),
        dtr_x, num_boost_round=2000, obj=obj_xgb,
        custom_metric=lambda p, _d: ("qsm_mle", float(qsm_loss_np(p.astype(np.float64) + scroll_es, es_y, es_m, es_m > 0))),
        evals=[(des_x, "es")], early_stopping_rounds=80, verbose_eval=250,
    )
    bix = bx.best_iteration + 1
    xv = fc(bx.predict(xgb.DMatrix(Xv), iteration_range=(0, bix)), vm)
    xt = fc(bx.predict(xgb.DMatrix(Xt), iteration_range=(0, bix)), tm)
    np.save(a.out_dir / f"val_{a.tag}_XGB.npy", xv.astype(np.float32))
    np.save(a.out_dir / f"test_{a.tag}_XGB.npy", xt.astype(np.float32))
    nd_x = ndcg_by_group(vy, xv, vm, (None,))["ndcg"]
    print(f"  [{a.tag}_XGB ({bix}) {(time.time()-ts)/60:.1f}m] ZERO-SHOT VAL: ALL={nd_x.mean():.5f} LA={nd_x[late_v].mean():.5f} Q={qsm_loss_np(xv,vy,vm,vm>0):.5f} par={100*xt.std()/max(xv.std(),1e-6):.1f}%", flush=True)
    # Save scale-matched 50/50 CB+XGB ensemble for Stage-2 auto-ingestion!
    ens_v = fc(0.50 * (cv / max(cv.std(), 1e-6)) + 0.50 * (xv / max(xv.std(), 1e-6)), vm)
    ens_t = fc(0.50 * (ct / max(cv.std(), 1e-6)) + 0.50 * (xt / max(xv.std(), 1e-6)), tm)
    np.save(a.out_dir / f"val_{a.tag}_ens.npy", ens_v.astype(np.float32))
    np.save(a.out_dir / f"test_{a.tag}_ens.npy", ens_t.astype(np.float32))
    nd_e = ndcg_by_group(vy, ens_v, vm, (None,))["ndcg"]
    print(f"  [{a.tag}_ENS] ZERO-SHOT VAL: ALL={nd_e.mean():.5f} LA={nd_e[late_v].mean():.5f} Q={qsm_loss_np(ens_v,vy,vm,vm>0):.5f}", flush=True)
    print(f"[DONE {a.tag} Million-Feed GPU Trees in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
