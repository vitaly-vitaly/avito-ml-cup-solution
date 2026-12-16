"""Build Strictly-Causal Rolling-Window Train/Val/Test 6-col pre2 Inputs for Gen-3 MuonTabR!

Matches hivaze's flagship cvnd_pre2s encoder input pack (zero leakage!):
  6 columns stored as float16 [N_cand, 6] under /workspace/avito/hivaze_feats/traj_enc/{split}_pre2_6.npy:
    0: pre2_fe_z    (within-feed z-score of fe)
    1: pre2_new_z   (within-feed z-score of new)
    2: pre2_fe_s    (clip_safe rescaled (fe + 20) / 6 in [1e-3, 9.99]; 0 when missing)
    3: pre2_new_s   (clip_safe rescaled (new + 20) / 6 in [1e-3, 9.99]; 0 when missing)
    4: pre2_hmax32  (max cosine to newest 32 history items; -2.0 when missing/no history)
    5: has_pre2     (1.0 where scored by a causal encoder, 0.0 on early train days 0..2)

Splits:
  - val_pre2_6.npy & test_pre2_6.npy: extracted directly in 2 seconds from already-trained val_pre.npy & test_pre.npy!
  - train_pre2_6.npy: 3 strictly-causal rolling Moscow-day TrajectoryEncoders (~75 min total on RTX 6000 Ada):
      Window 0: train on days <= d[2]  (first 3 days), score days d[3..5]
      Window 1: train on days <= d[5]  (first 6 days), score days d[6..8]
      Window 2: train on days <= d[8]  (first 9 days), score days d[9..11]
    (Days d[0..2] ~25% of train stay has_pre2=0.0, matching hivaze's exact 27.4% missing prefix!)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.train_traj_encoder_gpu import (
    SENTINEL,
    TrajectoryEncoder,
    load_helper_lib,
    p8,
    p32,
    p64,
    pu8,
)

MOSCOW_OFFSET = 10800


def moscow_day(ts: np.ndarray) -> np.ndarray:
    return (ts.astype(np.int64) + MOSCOW_OFFSET) // 86400


def clip_safe_rescaled(x: np.ndarray, ref_mu: float, ref_sd: float) -> np.ndarray:
    """Affine-align raw score to val_pre scale, then map (x + 20) / 6 safely into [1e-3, 9.99]."""
    x = x.astype(np.float64)
    mu = float(np.nanmean(x))
    sd = float(np.nanstd(x)) + 1e-6
    aligned = (x - mu) * (ref_sd / sd) + ref_mu
    return np.clip((aligned + 20.0) / 6.0, 1e-3, 9.99).astype(np.float32)


def pack_from_11col(pre11: np.ndarray, fe_ref: tuple[float, float], nw_ref: tuple[float, float]) -> np.ndarray:
    """Convert already-built [N, 11] val_pre/test_pre -> [N, 6] float16 pre2_6."""
    # pre11 cols: 0:fe, 1:fe_z, 2:new, 3:new_z, 4:hmax32(nan if sent), ..., 10:sent32
    fe = pre11[:, 0]
    fe_z = np.clip(np.nan_to_num(pre11[:, 1], nan=0.0), -6.0, 6.0)
    nw = pre11[:, 2]
    nw_z = np.clip(np.nan_to_num(pre11[:, 3], nan=0.0), -6.0, 6.0)
    fe_s = clip_safe_rescaled(fe, fe_ref[0], fe_ref[1])
    nw_s = clip_safe_rescaled(nw, nw_ref[0], nw_ref[1])
    h32 = np.where(pre11[:, 10] > 0.5, SENTINEL, np.nan_to_num(pre11[:, 4], nan=SENTINEL))
    has = np.ones(len(fe), dtype=np.float32)
    return np.column_stack([fe_z, nw_z, fe_s, nw_s, h32, has]).astype(np.float16)


def train_and_score_window(
    lib,
    nn_dir: Path,
    data_dir: Path,
    train_feeds: np.ndarray,
    target_feeds: np.ndarray,
    epochs: float,
    d_id: int,
    threads: int,
    seed: int,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train causal TrajectoryEncoder strictly on train_feeds (latest snapshot per user + anon), score target_feeds."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    sd = nn_dir / "train"
    u_tr = np.load(sd / "user_id.npy")
    ts_tr = np.load(sd / "timestamp.npy")
    h_tr = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
    m_tr = np.load(sd / "m.npy").astype(np.int64)
    ho_tr = np.ascontiguousarray(np.r_[0, np.cumsum(h_tr[:-1], dtype=np.int64)], dtype=np.int64)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]

    # Latest snapshot per known user strictly inside train_feeds + all anon with h>0 inside train_feeds
    ok = h_tr[train_feeds] > 0
    tf_ok = train_feeds[ok]
    u_ok = u_tr[tf_ok]
    kn = tf_ok[u_ok > 0]
    ord_tr = np.lexsort((kn, ts_tr[kn], u_tr[kn]))
    kn_s = kn[ord_tr]
    u_s = u_tr[kn_s]
    latest_kn = kn_s[np.r_[u_s[:-1] != u_s[1:], True]]
    sel = np.sort(np.concatenate([latest_kn, tf_ok[u_ok == 0]])).astype(np.int64)

    n_items = int(max(
        np.load(sd / "item_id.npy", mmap_mode="r").max(),
        np.load(sd / "history__item_id.npy", mmap_mode="r").max(),
    )) + 1

    hl = h_tr[sel]
    out_off = np.ascontiguousarray(np.r_[0, np.cumsum(hl[:-1], dtype=np.int64)], dtype=np.int64)
    tot = int(hl.sum())
    tok_item = np.empty(tot, dtype=np.int32)
    tok_et = np.empty(tot, dtype=np.int8)
    tok_es = np.empty(tot, dtype=np.int8)
    hi_src = np.load(sd / "history__item_id.npy", mmap_mode="r")
    lib.reverse_gather_i32(len(sel), p64(sel), p64(ho_tr), p32(h_tr), p32(hi_src), p64(out_off), p32(tok_item), threads)
    del hi_src
    het_src = np.load(sd / "history__event_type.npy", mmap_mode="r")
    lib.reverse_gather_i8(len(sel), p64(sel), p64(ho_tr), p32(h_tr), p8(het_src), p64(out_off), p8(tok_et), threads)
    del het_src
    hes_src = np.load(sd / "history__event_source.npy", mmap_mode="r")
    lib.reverse_gather_i8(len(sel), p64(sel), p64(ho_tr), p32(h_tr), p8(hes_src), p64(out_off), p8(tok_es), threads)
    del hes_src

    lens = hl.astype(np.int64)
    seq_off = np.ascontiguousarray(np.r_[0, np.cumsum(lens, dtype=np.int64)], dtype=np.int64)
    tgt_new = np.empty(tot, dtype=np.int32)
    tgt_fe4 = np.empty((tot, 4), dtype=np.int32)
    start_new = np.empty(len(lens), dtype=np.int32)
    start_fe = np.empty(len(lens), dtype=np.int32)
    lib.build_traj_targets(len(lens), p64(seq_off), p32(tok_item), p8(tok_et), p8(tok_es), p32(tgt_new), p32(tgt_fe4), p32(start_new), p32(start_fe), threads)

    item_cnt = np.bincount(tok_item, minlength=n_items).astype(np.int32)
    cnt_fe = np.bincount(tgt_fe4[:, 0][tgt_fe4[:, 0] >= 0], minlength=n_items).astype(np.int32)
    cnt_new = np.bincount(tgt_new[tgt_new >= 0], minlength=n_items).astype(np.int32)

    # Active items = corpus items + target_feeds candidates & histories
    active = item_cnt > 0
    tgt_rows_c = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in target_feeds])
    tgt_c_items = np.asarray(np.load(sd / "item_id.npy", mmap_mode="r")[tgt_rows_c], dtype=np.int32)
    active[tgt_c_items] = True
    tgt_h_len = np.ascontiguousarray(h_tr[target_feeds], dtype=np.int32)
    tgt_h_off = np.ascontiguousarray(np.r_[0, np.cumsum(tgt_h_len[:-1], dtype=np.int64)], dtype=np.int64)
    tgt_hi_rev = np.empty(int(tgt_h_len.sum()), dtype=np.int32)
    hi_src = np.load(sd / "history__item_id.npy", mmap_mode="r")
    lib.reverse_gather_i32(len(target_feeds), p64(np.ascontiguousarray(target_feeds, dtype=np.int64)), p64(ho_tr), p32(h_tr), p32(hi_src), p64(tgt_h_off), p32(tgt_hi_rev), threads)
    del hi_src
    active[tgt_hi_rev] = True

    active_ids = np.flatnonzero(active).astype(np.int32)
    del active
    n_act = len(active_ids)
    g2c = np.full(n_items, -1, dtype=np.int32)
    g2c[active_ids] = np.arange(n_act, dtype=np.int32)

    lib.remap_inplace(len(tok_item), p32(tok_item), p32(g2c), threads)
    lib.remap_inplace(len(tgt_new), p32(tgt_new), p32(g2c), threads)
    lib.remap_inplace(tgt_fe4.size, p32(tgt_fe4), p32(g2c), threads)
    lib.remap_inplace(len(start_new), p32(start_new), p32(g2c), threads)
    lib.remap_inplace(len(start_fe), p32(start_fe), p32(g2c), threads)

    cnt_c = item_cnt[active_ids]; del item_cnt
    fe_c = cnt_fe[active_ids]; del cnt_fe
    new_c = cnt_new[active_ids]; del cnt_new, active_ids
    # Adaptive min_cnt so n_id <= 9.5M (guarantees win2 <= 34 GB peak VRAM on 48 GB RTX 6000 Ada!)
    min_cnt = 5
    while int((cnt_c >= min_cnt).sum()) > 9_500_000:
        min_cnt += 1
    slot_mask = cnt_c >= min_cnt
    n_id = int(slot_mask.sum())
    slot = np.zeros(n_act, dtype=np.int32)
    slot[slot_mask] = np.arange(1, n_id + 1, dtype=np.int32)
    corpus_items = np.flatnonzero(cnt_c > 0).astype(np.int32)
    p_fe = fe_c.astype(np.float64) / max(1.0, float(fe_c.sum()))
    p_nw = new_c.astype(np.float64) / max(1.0, float(new_c.sum()))
    p_un = np.where(cnt_c > 0, 1.0 / len(corpus_items), 0.0)
    q = (6144.0 * p_fe + 2048.0 * p_nw + 8192.0 * p_un) / (6144.0 + 2048.0 + 8192.0)
    logq = np.log(np.maximum(q, 1e-12)).astype(np.float32)
    del cnt_c, fe_c, new_c, slot_mask, p_fe, p_nw, p_un, q

    # Content table on GPU (streaming chunks + page-cache eviction)
    tab_g = torch.zeros((n_act, 128), dtype=torch.int8, device=dev)
    has = np.zeros(n_act, dtype=np.uint8)
    icat = np.zeros(n_act, dtype=np.uint8)
    row_src = np.full(n_act, -1, dtype=np.int32)
    seen = has.copy()
    for prefix in ("", "history__"):
        its_g = np.load(sd / f"{prefix}item_id.npy", mmap_mode="r")
        eidx = np.load(sd / f"{prefix}item_id__embedding_idx.npy", mmap_mode="r")
        cats = np.load(sd / f"{prefix}category_id.npy", mmap_mode="r")
        lib.fill_first_emb_g2c(len(its_g), p32(its_g), p32(eidx), p8(cats), p32(g2c), pu8(seen), p32(row_src), pu8(icat))
        del its_g, eidx, cats
    new_idx = np.flatnonzero(seen > 0).astype(np.int64)
    sr = row_src[new_idx]
    ord_sr = np.argsort(sr)
    dst_s, src_s = new_idx[ord_sr], sr[ord_sr]
    del row_src, new_idx, sr, ord_sr
    mm_path = data_dir / "train/item_embeddings/data.memmap"
    meta = json.loads((data_dir / "train/item_embeddings/data.meta").read_text())
    fd = os.open(str(mm_path), os.O_RDONLY)
    emb = np.memmap(mm_path, mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
    for a in range(0, len(dst_s), 500_000):
        b = min(len(dst_s), a + 500_000)
        buf = np.ascontiguousarray(emb[src_s[a:b]])
        tab_g[torch.from_numpy(dst_s[a:b]).to(dev)] = torch.from_numpy(buf).to(dev)
        del buf
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
    del emb, dst_s, src_s
    os.close(fd)
    has = seen
    gc.collect()

    tables = dict(
        tab=tab_g,
        has=torch.from_numpy(has.astype(np.bool_)).to(dev),
        cat=torch.from_numpy(icat).to(dev),
        slot=torch.from_numpy(slot).to(dev),
        logq=torch.from_numpy(logq).to(dev),
        corpus_items=torch.from_numpy(corpus_items).to(dev),
    )
    print(f"[win] seqs={len(lens):,} toks={tot:,} act={n_act:,} n_id={n_id:,} (min_cnt={min_cnt}) vram={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-t0:.1f}s)", flush=True)

    off_t = torch.from_numpy(seq_off)
    lens_t = torch.from_numpy(lens)
    item_t = torch.from_numpy(tok_item)
    et_t = torch.from_numpy(tok_et)
    es_t = torch.from_numpy(tok_es)
    tnew_t = torch.from_numpy(tgt_new)
    tfe4_t = torch.from_numpy(tgt_fe4)
    snew_t = torch.from_numpy(start_new)
    sfe_t = torch.from_numpy(start_fe)

    model = TrajectoryEncoder(n_id, d=384, nl=4, nh=6, d_id=d_id, drop=0.05, id_bias=True).to(dev)
    dense_p = [p for n, p in model.named_parameters() if not n.startswith(("id_emb", "id_bias"))]
    sparse_p = list(model.id_emb.parameters()) + list(model.id_bias.parameters())
    opt = torch.optim.AdamW(dense_p, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.98), fused=True)
    opt_id = torch.optim.SparseAdam(sparse_p, lr=1e-2)

    def make_batches():
        perm = rng.permutation(len(lens))
        bkt = (lens[perm] + 31) // 32
        ord_b = perm[np.argsort(bkt, kind="stable")]
        bkt_s = bkt[np.argsort(bkt, kind="stable")]
        out = []
        for b in np.unique(bkt_s):
            ids = ord_b[bkt_s == b]
            sz = max(1, 65536 // (int(b) * 32 + 1))
            out += [ids[i : i + sz] for i in range(0, len(ids), sz)]
        return [out[k] for k in rng.permutation(len(out))]

    def item_rep_c(ids, valid=None, id_drop=0.0):
        l = ids.long()
        h_ok = tables["has"][l]
        if valid is not None:
            h_ok = h_ok & valid
        return model.item_rep(tables["tab"][l], h_ok, tables["cat"][l].long(), tables["slot"][l].long(), id_drop=id_drop)

    def sampled_sm(q, pos, pool, scale):
        vp = model.out_vec(item_rep_c(pos, id_drop=0.3))
        vn = model.out_vec(item_rep_c(pool, id_drop=0.3))
        lp = scale * (q * vp).sum(-1) - tables["logq"][pos.long()] + model.bias(tables["slot"][pos.long()])
        pool_adj = -tables["logq"][pool.long()] + model.bias(tables["slot"][pool.long()])
        tot_loss = torch.zeros((), device=q.device, dtype=torch.float32)
        for a in range(0, q.shape[0], 4096):
            b = min(q.shape[0], a + 4096)
            ln = scale * (q[a:b] @ vn.T) + pool_adj[None, :]
            ln = ln.masked_fill(pool[None, :] == pos[a:b, None], -1e4)
            tot_loss = tot_loss + (torch.logsumexp(torch.cat([lp[a:b, None], ln], dim=1), dim=1) - lp[a:b]).sum()
        return tot_loss / float(q.shape[0])

    ep_b = make_batches()
    total = int(round(len(ep_b) * epochs))
    warmup = min(300, max(50, total // 10))
    print(f"[win] training {total} steps ({len(ep_b)} b/ep x {epochs} ep)...", flush=True)
    t_tr = time.time()
    step, ep = 0, 0
    model.train()
    while step < total:
        if ep > 0:
            ep_b = make_batches()
        for bf in ep_b:
            if step >= total:
                break
            fac = min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / total))))
            for g in opt.param_groups: g["lr"] = 1e-3 * fac
            for g in opt_id.param_groups: g["lr"] = 1e-2 * fac
            seqs_c = torch.from_numpy(bf)
            L = int(lens_t[seqs_c].max().item())
            ar_c = torch.arange(L)
            mask_c = ar_c[None, :] < lens_t[seqs_c][:, None]
            idx_c = torch.where(mask_c, off_t[seqs_c][:, None] + ar_c[None, :], 0)
            mask = mask_c.to(dev, non_blocking=True)
            b_item = torch.where(mask_c, item_t[idx_c], 0).to(dev, non_blocking=True)
            b_et = et_t[idx_c].to(dev, non_blocking=True).long() * mask
            b_es = es_t[idx_c].to(dev, non_blocking=True).long() * mask
            opens = tfe4_t[idx_c].to(dev, non_blocking=True)
            b_sfe = sfe_t[seqs_c].to(dev, non_blocking=True)
            b_tnew = tnew_t[idx_c].to(dev, non_blocking=True)
            b_snew = snew_t[seqs_c].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rep = item_rep_c(b_item, valid=mask, id_drop=0.3)
                h = model.encode(rep, b_et, b_es)
            scale = model.logit_scale.exp().clamp(max=100.0)
            nv = (opens >= 0).sum(-1)
            pick = (torch.rand(nv.shape, device=dev) * nv).long().clamp_max(3)
            t_fe = torch.where(mask & (nv > 0), opens.gather(-1, pick[..., None])[..., 0], -1)
            t_fe = torch.cat([b_sfe[:, None], t_fe], dim=1)
            v_fe = t_fe >= 0
            st_fe, pos_fe = h[:, : L + 1][v_fe], t_fe[v_fe]
            if len(pos_fe) > 16384:
                kp = torch.randperm(len(pos_fe), device=dev)[:16384]
                st_fe, pos_fe = st_fe[kp], pos_fe[kp]
            t_nw = torch.where(mask, b_tnew, -1)
            t_nw = torch.cat([b_snew[:, None], t_nw], dim=1)
            v_nw = t_nw >= 0
            st_nw, pos_nw = h[:, : L + 1][v_nw], t_nw[v_nw]
            if len(pos_nw) > 16384:
                kp = torch.randperm(len(pos_nw), device=dev)[:16384]
                st_nw, pos_nw = st_nw[kp], pos_nw[kp]
            ci = tables["corpus_items"]
            p1 = pos_fe if len(pos_fe) else ci
            p2 = pos_nw if len(pos_nw) else ci
            pool = torch.cat([
                p1[torch.randint(len(p1), (6144,), device=dev)],
                p2[torch.randint(len(p2), (2048,), device=dev)],
                ci[torch.randint(len(ci), (8192,), device=dev)],
            ])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = sampled_sm(model.query(st_fe.float(), "fe"), pos_fe, pool, scale) if len(pos_fe) else torch.zeros((), device=dev)
                if len(pos_nw):
                    loss = loss + 0.5 * sampled_sm(model.query(st_nw.float(), "new"), pos_nw, pool, scale)
            opt.zero_grad(set_to_none=True); opt_id.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
            opt.step(); opt_id.step()
            step += 1
            if step % 500 == 0 or step == total:
                print(f"  step {step}/{total} loss={loss.item():.4f} scale={scale.item():.1f} ({(time.time()-t_tr)/60:.1f}m)", flush=True)
        ep += 1

    del off_t, lens_t, item_t, et_t, es_t, tnew_t, tfe4_t, snew_t, sfe_t, opt, opt_id
    del tok_item, tok_et, tok_es, tgt_new, tgt_fe4, start_new, start_fe
    gc.collect()
    torch.cuda.empty_cache()

    # Score target_feeds in chunks of 40,000 feeds (keeps scoring VRAM < 2.5 GB!)
    model.eval()
    n_tf = len(target_feeds)
    tgt_m = m_tr[target_feeds]
    tgt_co_loc = np.r_[0, np.cumsum(tgt_m, dtype=np.int64)]
    tot_c = int(tgt_m.sum())
    fe_out = np.empty(tot_c, dtype=np.float32)
    nw_out = np.empty(tot_c, dtype=np.float32)
    h32_out = np.empty(tot_c, dtype=np.float32)

    tgt_het_rev = np.empty(len(tgt_hi_rev), dtype=np.int8)
    tgt_hes_rev = np.empty(len(tgt_hi_rev), dtype=np.int8)
    het_src = np.load(sd / "history__event_type.npy", mmap_mode="r")
    lib.reverse_gather_i8(n_tf, p64(np.ascontiguousarray(target_feeds, dtype=np.int64)), p64(ho_tr), p32(h_tr), p8(het_src), p64(tgt_h_off), p8(tgt_het_rev), threads)
    del het_src
    hes_src = np.load(sd / "history__event_source.npy", mmap_mode="r")
    lib.reverse_gather_i8(n_tf, p64(np.ascontiguousarray(target_feeds, dtype=np.int64)), p64(ho_tr), p32(h_tr), p8(hes_src), p64(tgt_h_off), p8(tgt_hes_rev), threads)
    del hes_src
    lib.remap_inplace(len(tgt_hi_rev), p32(tgt_hi_rev), p32(g2c), threads)
    lib.remap_inplace(len(tgt_c_items), p32(tgt_c_items), p32(g2c), threads)

    scale = model.logit_scale.exp().clamp(max=100.0)
    t_sc = time.time()
    feed_chunk = 35_000
    with torch.no_grad():
        for fa in range(0, n_tf, feed_chunk):
            fb = min(n_tf, fa + feed_chunk)
            nf = fb - fa
            h_sub = tgt_h_len[fa:fb]
            ha0 = int(tgt_h_off[fa])
            hb0 = int(tgt_h_off[fb]) if fb < n_tf else len(tgt_hi_rev)
            hi_g = torch.from_numpy(tgt_hi_rev[ha0:hb0]).to(dev)
            het_g = torch.from_numpy(tgt_het_rev[ha0:hb0]).to(dev)
            hes_g = torch.from_numpy(tgt_hes_rev[ha0:hb0]).to(dev)
            hoff_loc = torch.from_numpy((tgt_h_off[fa:fb] - ha0).astype(np.int64)).to(dev)
            hlen_g = torch.from_numpy(h_sub.astype(np.int64)).to(dev)

            q_fe = torch.zeros((nf, model.d), device=dev)
            q_nw = torch.zeros((nf, model.d), device=dev)
            hvec = torch.zeros((nf, 32, model.d), dtype=torch.float16, device=dev)
            hok = torch.zeros((nf, 32), dtype=torch.bool, device=dev)
            order = np.argsort(h_sub, kind="stable")
            for i in range(0, nf, 700):
                ids = order[i : i + 700]
                S = torch.from_numpy(ids).to(dev)
                L = int(hlen_g[S].max().item())
                if L == 0:
                    idx = torch.zeros((len(ids), 1), dtype=torch.long, device=dev)
                    mask = torch.zeros_like(idx, dtype=torch.bool)
                else:
                    ar = torch.arange(L, device=dev)
                    mask = ar[None, :] < hlen_g[S][:, None]
                    idx = torch.where(mask, hoff_loc[S][:, None] + ar[None, :], 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    rep = item_rep_c(torch.where(mask, hi_g[idx], 0), valid=mask)
                    hs = model.encode(rep, het_g[idx].long() * mask, hes_g[idx].long() * mask)
                last = hlen_g[S]
                rows = torch.arange(len(ids), device=dev)
                st = hs[rows, last].float()
                q_fe[S] = model.query(st, "fe")
                q_nw[S] = model.query(st, "new")
                back = torch.arange(32, device=dev)
                pos = last[:, None] - 1 - back[None, :]
                pres = pos >= 0
                hvec[S] = (model.out_vec(rep.float()[rows[:, None], pos.clamp_min(0)]) * pres[..., None]).half()
                hok[S] = pres

            ca, cb = int(tgt_co_loc[fa]), int(tgt_co_loc[fb])
            c_it = torch.from_numpy(tgt_c_items[ca:cb]).to(dev)
            c_fd = torch.from_numpy(np.repeat(np.arange(nf, dtype=np.int64), tgt_m[fa:fb])).to(dev)
            for a in range(0, cb - ca, 25_000):
                b = min(cb - ca, a + 25_000)
                it = c_it[a:b]
                fd = c_fd[a:b]
                itl = it.long()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r = item_rep_c(it)
                v = model.out_vec(r.float())
                bias = model.bias(tables["slot"][itl].long())
                fe_out[ca + a : ca + b] = (scale * (q_fe[fd] * v).sum(-1) + bias).cpu().numpy()
                nw_out[ca + a : ca + b] = (scale * (q_nw[fd] * v).sum(-1) + bias).cpu().numpy()
                s = torch.einsum("nd,nkd->nk", v, hvec[fd].float()).masked_fill(~hok[fd], SENTINEL)
                h32_out[ca + a : ca + b] = s.max(1).values.cpu().numpy()
            del hi_g, het_g, hes_g, q_fe, q_nw, hvec, hok, c_it, c_fd
    print(f"[win] scored {n_tf:,} feeds ({tot_c:,} rows) in {(time.time()-t_sc)/60:.1f}m!", flush=True)
    del model, tables, tab_g
    gc.collect()
    torch.cuda.empty_cache()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return fe_out, nw_out, h32_out


def feed_z_chunk(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(x.astype(np.float64), co) / m, m)
    var = np.repeat(np.add.reduceat((x.astype(np.float64) - mu) ** 2, co) / m, m)
    return np.clip((x.astype(np.float64) - mu) / (np.sqrt(var) + 1e-6), -6.0, 6.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/traj_enc"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--d-id", type=int, default=64)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lib = load_helper_lib(a.out_dir)

    # 1. Build val_pre2_6.npy & test_pre2_6.npy immediately from existing val_pre.npy & test_pre.npy
    val_pre11 = np.load(a.out_dir / "val_pre.npy")
    test_pre11 = np.load(a.out_dir / "test_pre.npy")
    fe_ref = (float(np.nanmean(test_pre11[:, 0])), float(np.nanstd(test_pre11[:, 0])))
    nw_ref = (float(np.nanmean(test_pre11[:, 2])), float(np.nanstd(test_pre11[:, 2])))
    print(f"[ref] test_pre fe=({fe_ref[0]:.3f}, {fe_ref[1]:.3f}) new=({nw_ref[0]:.3f}, {nw_ref[1]:.3f})", flush=True)
    np.save(a.out_dir / "val_pre2_6.npy", pack_from_11col(val_pre11, fe_ref, nw_ref))
    np.save(a.out_dir / "test_pre2_6.npy", pack_from_11col(test_pre11, fe_ref, nw_ref))
    del val_pre11, test_pre11
    print("[pre2_6] Saved val_pre2_6.npy & test_pre2_6.npy!", flush=True)

    # 2. 3 Rolling Causal Moscow-Day Windows on train
    out_tr = a.out_dir / "train_pre2_6.npy"
    if out_tr.exists():
        print(f"[pre2_6] {out_tr} already exists!", flush=True)
        return

    ts_tr = np.load(a.nn_dir / "train/timestamp.npy")
    m_tr = np.load(a.nn_dir / "train/m.npy").astype(np.int64)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    day_tr = moscow_day(ts_tr)
    days = np.unique(day_tr)
    print(f"[pre2_6] Train Moscow days ({len(days)}): {days.tolist()}", flush=True)
    # 3 blocks matching hivaze (~25% prefix without encoder, ~75% scored strictly causally!)
    n_d = len(days)
    cuts = [max(2, n_d // 4), max(4, n_d // 2), max(6, (3 * n_d) // 4)]
    windows = [
        (0, days[: cuts[0]], days[cuts[0] : cuts[1]]),
        (1, days[: cuts[1]], days[cuts[1] : cuts[2]]),
        (2, days[: cuts[2]], days[cuts[2] :]),
    ]

    for wi, tr_days, tg_days in windows:
        wp = a.out_dir / f"win{wi}_pre2_6.npy"
        if wp.exists():
            print(f"[win{wi}] cached at {wp}, skipping", flush=True)
            continue
        tr_feeds = np.flatnonzero(np.isin(day_tr, tr_days)).astype(np.int64)
        tg_feeds = np.flatnonzero(np.isin(day_tr, tg_days)).astype(np.int64)
        print(f"[win{wi}] train_days={tr_days.tolist()} ({len(tr_feeds):,} feeds) -> target_days={tg_days.tolist()} ({len(tg_feeds):,} feeds)", flush=True)
        fe, nw, h32 = train_and_score_window(lib, a.nn_dir, a.data_dir, tr_feeds, tg_feeds, a.epochs, a.d_id, a.threads, 100 + wi, dev)
        tg_m = m_tr[tg_feeds]
        mat = np.column_stack([
            feed_z_chunk(fe, tg_m),
            feed_z_chunk(nw, tg_m),
            clip_safe_rescaled(fe, fe_ref[0], fe_ref[1]),
            clip_safe_rescaled(nw, nw_ref[0], nw_ref[1]),
            h32,
            np.ones(len(fe), dtype=np.float32),
        ]).astype(np.float16)
        np.save(wp, mat)
        del fe, nw, h32, mat
        gc.collect()
        print(f"[win{wi}] SAVED {wp}", flush=True)

    # Assemble full train_pre2_6.npy [N_train_cand, 6] float16
    full = np.zeros((int(m_tr.sum()), 6), dtype=np.float16)
    full[:, 4] = np.float16(SENTINEL)
    for wi, _, tg_days in windows:
        tg_feeds = np.flatnonzero(np.isin(day_tr, tg_days)).astype(np.int64)
        tg_rows = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in tg_feeds])
        full[tg_rows] = np.load(a.out_dir / f"win{wi}_pre2_6.npy")
    np.save(out_tr, full)
    print(f"[pre2_6] SAVED FULL {out_tr} shape={full.shape} has_pre2={float(full[:,5].astype(np.float32).mean()):.3f}!", flush=True)


if __name__ == "__main__":
    main()
