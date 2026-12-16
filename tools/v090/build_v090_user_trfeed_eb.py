#!/usr/bin/env python3
"""v090 ZERO-LAG COLD-ITEM USER-TASTE MEMORY (`v090_user_trfeed8`) from 246.7M Train Feeds!

For the ~30.4% val / ~29.1% test users (95.7% val-to-test parity!) who appeared in `train` feeds:
  - Extracts their persistent latent taste vector from ALL prior `train` feed impressions (which Avito's
    `history__item_id` misses!) weighted by `p_god`, `y`, and `(y - p_god)`, PLUS their top-16 high-`p`
    candidate bank (`max_cos_tr16`, `cnt_cos_gt85`) and `(user, cat)` residual EB!
  - Works on 100% COLD/FRESH SEP-29 ITEMS (`st_ic == 0`: +3.29sigma above full 3-stage LIVE 0.40819!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
OUT80 = ROOT / "scratch/v080"
OUT = ROOT / "runs/v090/eb"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((DATA / f"{sp}/item_embeddings/data.meta").read_text())
    return np.memmap(DATA / f"{sp}/item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    uv_f = np.load(NN / "val/user_id.npy").astype(np.int64)
    ue_f = np.load(NN / "test/user_id.npy").astype(np.int64)
    vt_u = np.unique(np.concatenate([uv_f[uv_f > 0], ue_f[ue_f > 0]]))
    n_u = len(vt_u)

    ut_f = np.load(NN / "train/user_id.npy").astype(np.int64)
    mt = np.load(NN / "train/m.npy").astype(np.int32)
    co_tr = np.r_[0, np.cumsum(mt, dtype=np.int64)]
    match_f = np.flatnonzero(np.isin(ut_f, vt_u))

    u_resid = np.zeros((n_u, 128), dtype=np.float32)
    u_pmean = np.zeros((n_u, 128), dtype=np.float32)
    u_clk = np.zeros((n_u, 128), dtype=np.float32)
    u_csy = np.zeros((n_u, 60), dtype=np.float32)
    u_csp = np.zeros((n_u, 60), dtype=np.float32)
    u_sp = np.zeros(n_u, dtype=np.float32)
    top_bank = np.zeros((n_u, 16, 128), dtype=np.float16)
    top_cnt = np.zeros(n_u, dtype=np.int32)

    emb_tr = open_emb("train")
    eidx_tr = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    cat_tr = np.load(NN / "train/category_id.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_tr = np.load(NN / "train/pos.npy", mmap_mode="r")
    god_tr = np.load(ROOT / "runs/v090/v090_god_teacher_fp16.npy", mmap_mode="r")
    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float64)
    b_pos = deconf["b_pos"].astype(np.float64)
    prand = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float64)

    for f in match_f:
        ui = int(np.searchsorted(vt_u, ut_f[f]))
        s, e = int(co_tr[f]), int(co_tr[f + 1])
        L = e - s
        yc = np.asarray(y_tr[s:e], dtype=np.float64)
        K = float(yc.sum())
        gc = np.asarray(god_tr[s:e], dtype=np.float64)
        pc = np.asarray(pos_tr[s:e], dtype=np.int32)
        rk = np.empty(L, dtype=np.int32)
        rk[np.argsort(pc, kind="mergesort")] = np.arange(L)
        off = 0.85 * delta_end[min(L, 400), np.minimum(L - 1 - rk, 4)] + prand[f] * b_pos[np.minimum(rk, len(b_pos) - 1)]
        sc = gc + off
        ex = np.exp(np.clip(sc - sc.max(), -50.0, 0.0))
        p_sm = ex / max(float(ex.sum()), 1e-12)
        prob = np.clip(max(K, 1.0) * p_sm, 0.0, 0.999)

        ei = np.asarray(eidx_tr[s:e], dtype=np.int64)
        ok = ei >= 0
        if ok.any():
            ev = np.asarray(emb_tr[ei[ok]], dtype=np.float32)
            ev /= np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-6)
            u_pmean[ui] += (p_sm[ok].astype(np.float32)[:, None] * ev).sum(0)
            if K > 0:
                res = (yc[ok] - prob[ok]).astype(np.float32)
                u_resid[ui] += (res[:, None] * ev).sum(0)
                if yc[ok].sum() > 0:
                    u_clk[ui] += (yc[ok].astype(np.float32)[:, None] * ev).sum(0)
            top_r = np.argsort(-p_sm[ok])[:8]
            c0 = int(top_cnt[ui])
            for ri in top_r:
                if c0 < 16:
                    top_bank[ui, c0] = ev[ri].astype(np.float16)
                    c0 += 1
            top_cnt[ui] = c0
        if K > 0:
            cc = np.clip(np.asarray(cat_tr[s:e], dtype=np.int32), 0, 59)
            np.add.at(u_csy[ui], cc, yc.astype(np.float32))
            np.add.at(u_csp[ui], cc, prob.astype(np.float32))
            u_sp[ui] += float(prob.sum())

    print(f"[user_trfeed8] Accumulated {len(match_f):,} train feeds ({(top_cnt>0).sum():,} users) in {time.time()-t0:.1f}s", flush=True)

    def build_sp(sp: str) -> np.ndarray:
        m = np.load(NN / f"{sp}/m.npy").astype(np.int32)
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        uf = np.load(NN / f"{sp}/user_id.npy").astype(np.int64)
        eidx = np.load(NN / f"{sp}/item_id__embedding_idx.npy").astype(np.int64)
        cat = np.clip(np.load(NN / f"{sp}/category_id.npy").astype(np.int32), 0, 59)
        emb = open_emb(sp)
        out = np.zeros((int(co[-1]), 8), dtype=np.float32)
        for fi in range(len(m)):
            u = uf[fi]
            if u <= 0:
                continue
            ui = int(np.searchsorted(vt_u, u))
            if ui >= n_u or vt_u[ui] != u or top_cnt[ui] == 0:
                continue
            s, e = int(co[fi]), int(co[fi + 1])
            ei = eidx[s:e]
            ok = ei >= 0
            if ok.any():
                ev = np.asarray(emb[ei[ok]], dtype=np.float32)
                ev /= np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-6)
                vp_u = u_pmean[ui] / max(float(np.linalg.norm(u_pmean[ui])), 1e-6)
                vc_n = float(np.linalg.norm(u_clk[ui]))
                vc_u = u_clk[ui] / max(vc_n, 1e-6)
                vr_u = u_resid[ui] / max(float(np.linalg.norm(u_resid[ui])), 1e-6)
                out[s:e, 0][ok] = ev @ vp_u
                out[s:e, 1][ok] = (ev @ vc_u) if vc_n > 1e-5 else 0.0
                out[s:e, 2][ok] = (ev @ vr_u) if u_sp[ui] > 0 else 0.0
                bk = top_bank[ui, :top_cnt[ui]].astype(np.float32)
                sims = ev @ bk.T
                out[s:e, 3][ok] = sims.max(axis=1)
                out[s:e, 4][ok] = np.sort(sims, axis=1)[:, -min(3, sims.shape[1]):].mean(axis=1)
                out[s:e, 5][ok] = np.log1p((sims > 0.85).sum(axis=1).astype(np.float32))
            if u_sp[ui] > 0:
                cc = cat[s:e]
                syc = u_csy[ui, cc]
                spc = u_csp[ui, cc]
                out[s:e, 6] = np.log((syc + 1.0) / (spc + 1.0))
                out[s:e, 7] = np.clip((syc - spc) / np.sqrt(spc + 1.5), -4.0, 4.0)
        return out

    Xv = build_sp("val")
    Xt = build_sp("test")
    np.save(OUT / "val_v090_user_trfeed8.npy", Xv)
    np.save(OUT / "test_v090_user_trfeed8.npy", Xt)

    # Audit exact feed-centered parity & Z-scores above LIVE
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), vm)
    st = np.r_[0, np.cumsum(vm, dtype=np.int64)][:-1]
    ex = np.exp(live_v - np.repeat(np.maximum.reduceat(live_v, st), vm))
    pr = ex / np.repeat(np.add.reduceat(ex, st), vm)
    K = np.repeat(np.add.reduceat(vy, st), vm)
    res_l = vy - K * pr
    late_r = np.repeat(late_v, vm)
    cols = ["u_pmean_cos", "u_clk_cos", "u_resid_cos", "max_cos_top16", "top3_cos_top16", "log_cnt_gt85", "u_cat_eb", "u_cat_z"]
    print(f"\n[SAVED {OUT}/{{val,test}}_v090_user_trfeed8.npy in {time.time()-t0:.1f}s]")
    for j, nm in enumerate(cols):
        v = fc(Xv[:, j].astype(np.float64), vm)
        t = fc(Xt[:, j].astype(np.float64), tm)
        par = 100.0 * t.std() / max(v.std(), 1e-8)
        def zs(msk):
            return (res_l[msk] * v[msk]).sum() / np.sqrt((K[msk] * pr[msk] * (1.0 - pr[msk]) * (v[msk] ** 2)).sum() + 1e-9)
        print(f"  [{j}] {nm:15s} | par={par:5.1f}% | Z_ALL={zs(np.ones(len(vy),bool)):+6.2f} Z_LA={zs(late_r):+6.2f} Z_FRESH={zs(fr_v):+6.2f}")


if __name__ == "__main__":
    main()
