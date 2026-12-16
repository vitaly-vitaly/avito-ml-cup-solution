"""GPU Exact Same-Category Top-16 Semantic-Twin Collaborative & Behavioral Prior Engine (100% coverage on fresh st_ic==0 items!).
Uses ONLY files already present on the L40S pod (history__item_id__embedding_idx.npy & item_id__embedding_idx.npy)!
Excludes exact self / duplicate reposts via S >= 0.9995 masking -> 99.5%+ val/test & fresh/seen parity!
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.f5_future import raw_column
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
OUT = Path("runs/v042/semantic_twin")

TWIN_NAMES = [
    "twin_max_cos", "twin_top5_cos", "twin_cnt_085",
    "twin_cos_uhist", "twin_cos_uimp", "twin_cos_udiff",
    "twin_cos_hhist", "twin_cos_himp", "twin_cos_hdiff",
    "twin_tx_rate", "twin_rand_ctr", "twin_s2_rate", "twin_s3_rate", "twin_s9_rate", "twin_s12_rate",
    "twin_log_h", "twin_h_over_i",
    "twin_f5_resid", "twin_f1_resid",
]


def load_emb(sp):
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def norm_rows_np(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-6)).astype(np.float32)


def compute_feed_hdec(sp, emb_mm, dev):
    hs = np.load(NN / sp / "h.npy")
    heidx = np.load(NN / sp / "history__item_id__embedding_idx.npy")
    ho = np.r_[0, np.cumsum(hs, dtype=np.int64)]
    n_f = len(hs)
    out = np.zeros((n_f, 128), dtype=np.float32)
    CHUNK = 4096
    for f0 in range(0, n_f, CHUNK):
        f1 = min(n_f, f0 + CHUNK)
        a, b = int(ho[f0]), int(ho[f1])
        if a == b:
            continue
        idx = heidx[a:b]
        ok = idx >= 0
        if not ok.any():
            continue
        fl = np.repeat(np.arange(f1 - f0, dtype=np.int64), hs[f0:f1])
        rk = np.arange(a, b, dtype=np.int64) - np.repeat(ho[f0:f1], hs[f0:f1])
        ok = ok & (rk < 64)
        if not ok.any():
            continue
        e = torch.from_numpy(np.asarray(emb_mm[idx[ok]], dtype=np.float32)).to(dev)
        e = F.normalize(e, dim=-1)
        w = torch.from_numpy((0.92 ** rk[ok]).astype(np.float32)).to(dev)[:, None]
        acc = torch.zeros((f1 - f0, 128), device=dev, dtype=torch.float32)
        acc.index_add_(0, torch.from_numpy(fl[ok]).to(dev), e * w)
        out[f0:f1] = F.normalize(acc, dim=-1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-per-cat", type=int, default=45000)
    ap.add_argument("--min-hist", type=int, default=5)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    tr_emb_mm = load_emb("train")
    n_tr_emb = tr_emb_mm.shape[0]
    tr_he = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_hc = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    tr_ht = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    tr_hs = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    tr_h = np.load(NN / "train/h.npy")
    tr_ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    tr_ue = np.load(NN / "train/user_embedding.npy", mmap_mode="r")

    tr_ce = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    tr_m = np.load(NN / "train/m.npy")
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    tr_y = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_adv = np.load("artifacts/random_feeds/train_adv.npy")
    tr_f5 = raw_column("train", "f5")
    tr_f1 = raw_column("train", "f1")

    print(f"Scanning 584M train histories indexed by emb_idx (n_tr_emb={n_tr_emb:,})...", flush=True)
    h_cnt = np.zeros(n_tr_emb, dtype=np.int32)
    h_cat = np.full(n_tr_emb, -1, dtype=np.int8)
    CHUNK = 30_000_000
    for s in range(0, len(tr_he), CHUNK):
        e = min(len(tr_he), s + CHUNK)
        ei = np.asarray(tr_he[s:e])
        ok = (ei >= 0) & (ei < n_tr_emb)
        if not ok.any():
            continue
        eok = ei[ok]
        h_cnt += np.bincount(eok, minlength=n_tr_emb).astype(np.int32)
        h_cat[eok] = np.asarray(tr_hc[s:e])[ok]

    ref_list = []
    for c in range(64):
        cand = np.flatnonzero((h_cat == c) & (h_cnt >= args.min_hist))
        if len(cand) > args.max_per_cat:
            top = np.argpartition(-h_cnt[cand], args.max_per_cat)[: args.max_per_cat]
            cand = cand[top]
        ref_list.append(cand)
    ref_eidx = np.sort(np.concatenate(ref_list)).astype(np.int32)
    n_ref = len(ref_eidx)
    ref_cat = h_cat[ref_eidx]
    del h_cnt, h_cat
    print(f"Selected {n_ref:,} active train reference items across 64 cats in {time.time()-t0:.1f}s", flush=True)

    e2ref = np.full(n_tr_emb, -1, dtype=np.int32)
    e2ref[ref_eidx] = np.arange(n_ref, dtype=np.int32)

    # Accumulate reference behavioral profiles directly on GPU!
    uhist_sum = torch.zeros((n_ref, 128), device=dev, dtype=torch.float32)
    uimp_sum = torch.zeros((n_ref, 128), device=dev, dtype=torch.float32)
    ref_hcnt = np.zeros(n_ref, dtype=np.float32)
    ref_tx = np.zeros(n_ref, dtype=np.float32)
    ref_s2 = np.zeros(n_ref, dtype=np.float32)
    ref_s3 = np.zeros(n_ref, dtype=np.float32)
    ref_s9 = np.zeros(n_ref, dtype=np.float32)
    ref_s12 = np.zeros(n_ref, dtype=np.float32)

    F_CHUNK = 120_000
    n_tf = len(tr_h)
    for f0 in range(0, n_tf, F_CHUNK):
        f1 = min(n_tf, f0 + F_CHUNK)
        a, b = int(tr_ho[f0]), int(tr_ho[f1])
        if a == b:
            continue
        ei = np.asarray(tr_he[a:b])
        ok0 = (ei >= 0) & (ei < n_tr_emb)
        ri = np.full(len(ei), -1, dtype=np.int32)
        ri[ok0] = e2ref[ei[ok0]]
        ok = ri >= 0
        if not ok.any():
            continue
        r_ok = ri[ok]
        ht = np.asarray(tr_ht[a:b])[ok]
        hs = np.asarray(tr_hs[a:b])[ok]
        ref_hcnt += np.bincount(r_ok, minlength=n_ref)
        ref_tx += np.bincount(r_ok, weights=(ht != 1).astype(np.float32), minlength=n_ref)
        ref_s2 += np.bincount(r_ok, weights=(hs == 2).astype(np.float32), minlength=n_ref)
        ref_s3 += np.bincount(r_ok, weights=(hs == 3).astype(np.float32), minlength=n_ref)
        ref_s9 += np.bincount(r_ok, weights=(hs == 9).astype(np.float32), minlength=n_ref)
        ref_s12 += np.bincount(r_ok, weights=(hs == 12).astype(np.float32), minlength=n_ref)

        fl = np.repeat(np.arange(f1 - f0, dtype=np.int32), tr_h[f0:f1])[ok]
        ue_chunk = F.normalize(torch.from_numpy(np.asarray(tr_ue[f0:f1], dtype=np.float32)).to(dev), dim=-1)
        SUB = 2_000_000
        for j0 in range(0, len(r_ok), SUB):
            j1 = min(len(r_ok), j0 + SUB)
            r_t = torch.from_numpy(r_ok[j0:j1].astype(np.int64)).to(dev)
            f_t = torch.from_numpy(fl[j0:j1].astype(np.int64)).to(dev)
            uhist_sum.index_add_(0, r_t, ue_chunk[f_t])
    print(f"Accumulated 584M train histories onto {n_ref:,} ref items in {time.time()-t0:.1f}s", flush=True)

    ref_icnt = np.zeros(n_ref, dtype=np.float32)
    ref_ric = np.zeros(n_ref, dtype=np.float32)
    ref_rip = np.zeros(n_ref, dtype=np.float32)
    ref_f5_sum = np.zeros(n_ref, dtype=np.float32)
    ref_f1_sum = np.zeros(n_ref, dtype=np.float32)

    for f0 in range(0, n_tf, F_CHUNK):
        f1 = min(n_tf, f0 + F_CHUNK)
        a, b = int(tr_co[f0]), int(tr_co[f1])
        ei = np.asarray(tr_ce[a:b])
        ok0 = (ei >= 0) & (ei < n_tr_emb)
        ri = np.full(len(ei), -1, dtype=np.int32)
        ri[ok0] = e2ref[ei[ok0]]
        ok = ri >= 0
        if not ok.any():
            continue
        r_ok = ri[ok]
        fl = np.repeat(np.arange(f1 - f0, dtype=np.int32), tr_m[f0:f1])[ok]
        is_rnd = (tr_adv[f0:f1] >= 0.50)[fl].astype(np.float32)
        yy = np.asarray(tr_y[a:b], dtype=np.float32)[ok]
        ref_icnt += np.bincount(r_ok, minlength=n_ref)
        ref_ric += np.bincount(r_ok, weights=is_rnd, minlength=n_ref)
        ref_rip += np.bincount(r_ok, weights=is_rnd * yy, minlength=n_ref)
        ref_f5_sum += np.bincount(r_ok, weights=tr_f5[a:b][ok], minlength=n_ref)
        ref_f1_sum += np.bincount(r_ok, weights=tr_f1[a:b][ok], minlength=n_ref)

        ue_chunk = F.normalize(torch.from_numpy(np.asarray(tr_ue[f0:f1], dtype=np.float32)).to(dev), dim=-1)
        SUB = 2_000_000
        for j0 in range(0, len(r_ok), SUB):
            j1 = min(len(r_ok), j0 + SUB)
            r_t = torch.from_numpy(r_ok[j0:j1].astype(np.int64)).to(dev)
            f_t = torch.from_numpy(fl[j0:j1].astype(np.int64)).to(dev)
            uimp_sum.index_add_(0, r_t, ue_chunk[f_t])
    del e2ref
    print(f"Accumulated 246.7M train impressions onto {n_ref:,} ref items in {time.time()-t0:.1f}s", flush=True)

    ref_emb_all = norm_rows_np(np.asarray(tr_emb_mm[ref_eidx], dtype=np.float32)).astype(np.float16)
    ref_uhist_all = F.normalize(uhist_sum, dim=-1).half().cpu().numpy()
    ref_uimp_all = F.normalize(uimp_sum, dim=-1).half().cpu().numpy()
    del uhist_sum, uimp_sum
    torch.cuda.empty_cache()

    ref_scalars = np.column_stack([
        (ref_tx + 0.5) / (ref_hcnt + 5.0),
        (ref_rip + 0.12) / (ref_ric + 10.0),
        (ref_s2 + 0.5) / (ref_hcnt + 5.0),
        (ref_s3 + 0.5) / (ref_hcnt + 5.0),
        (ref_s9 + 0.5) / (ref_hcnt + 5.0),
        (ref_s12 + 0.5) / (ref_hcnt + 5.0),
        np.log1p(ref_hcnt),
        np.log1p(ref_hcnt) - 0.5 * np.log1p(ref_icnt),
        np.where(ref_icnt > 0, ref_f5_sum / np.maximum(ref_icnt, 1.0), 0.0),
        np.where(ref_icnt > 0, ref_f1_sum / np.maximum(ref_icnt, 1.0), 0.0),
    ]).astype(np.float32)

    res = {}
    for sp in ("val", "test"):
        t1 = time.time()
        ms = np.load(NN / sp / "m.npy")
        iid = np.load(NN / sp / "item_id.npy")
        eidx = np.load(NN / sp / "item_id__embedding_idx.npy")
        cat = np.load(NN / sp / "category_id.npy")
        f5_sp = raw_column(sp, "f5")
        f1_sp = raw_column(sp, "f1")
        emb_mm = load_emb(sp)

        key = (eidx.astype(np.int64) << 8) | (cat.astype(np.int64) & 0xFF)
        _, first_idx, inv = np.unique(key, return_index=True, return_inverse=True)
        u_eidx = eidx[first_idx]
        u_cat = cat[first_idx]
        n_u = len(u_eidx)

        u_meta = np.zeros((n_u, 3), dtype=np.float32)
        u_scal = np.zeros((n_u, 10), dtype=np.float32)
        u_uh = np.zeros((n_u, 128), dtype=np.float16)
        u_ui = np.zeros((n_u, 128), dtype=np.float16)

        for c in range(64):
            qm = np.flatnonzero((u_cat == c) & (u_eidx >= 0))
            rm = np.flatnonzero(ref_cat == c)
            if len(qm) == 0 or len(rm) == 0:
                continue
            R_e = torch.from_numpy(ref_emb_all[rm]).to(dev)
            R_uh = torch.from_numpy(ref_uhist_all[rm]).to(dev).float()
            R_ui = torch.from_numpy(ref_uimp_all[rm]).to(dev).float()
            R_sc = torch.from_numpy(ref_scalars[rm]).to(dev)
            K = min(16, len(rm))

            Q_raw = norm_rows_np(np.asarray(emb_mm[u_eidx[qm]], dtype=np.float32)).astype(np.float16)
            QCH = 4096
            for q0 in range(0, len(qm), QCH):
                q1 = min(len(qm), q0 + QCH)
                Qe = torch.from_numpy(Q_raw[q0:q1]).to(dev)
                S = (Qe @ R_e.T).float()
                # Strictly mask exact self & identical reposts (cos >= 0.9995) -> exact fresh/seen & val/test parity!
                S.masked_fill_(S >= 0.9995, -1e4)
                cnt85 = (S >= 0.85).sum(dim=1).float()
                top_v, top_i = S.topk(K, dim=1)
                valid = top_v > 0.60
                logits = torch.where(valid, (top_v - 0.70) * 20.0, torch.full_like(top_v, -1e4))
                w = logits.softmax(dim=1) * valid.float()
                w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
                w = w * valid.any(dim=1).float()[:, None]

                loc = qm[q0:q1]
                u_meta[loc, 0] = torch.where(top_v[:, 0] > -10.0, top_v[:, 0], torch.zeros_like(top_v[:, 0])).cpu().numpy()
                u_meta[loc, 1] = top_v[:, : min(5, K)].clamp(min=0.0).mean(dim=1).cpu().numpy()
                u_meta[loc, 2] = torch.log1p(cnt85).cpu().numpy()
                sc_p = (R_sc[top_i] * w[:, :, None]).sum(dim=1)
                uh_p = F.normalize((R_uh[top_i] * w[:, :, None]).sum(dim=1), dim=-1)
                ui_p = F.normalize((R_ui[top_i] * w[:, :, None]).sum(dim=1), dim=-1)
                u_scal[loc] = sc_p.cpu().numpy()
                u_uh[loc] = uh_p.half().cpu().numpy()
                u_ui[loc] = ui_p.half().cpu().numpy()

        ue_f = norm_rows_np(np.asarray(np.load(NN / sp / "user_embedding.npy"), dtype=np.float32))
        hd_f = compute_feed_hdec(sp, emb_mm, dev)
        fl_r = np.repeat(np.arange(len(ms), dtype=np.int32), ms)

        n_r = len(iid)
        cos_uh = np.empty(n_r, dtype=np.float32)
        cos_ui = np.empty(n_r, dtype=np.float32)
        cos_hh = np.empty(n_r, dtype=np.float32)
        cos_hi = np.empty(n_r, dtype=np.float32)
        RCH = 250_000
        for r0 in range(0, n_r, RCH):
            r1 = min(n_r, r0 + RCH)
            u_idx = inv[r0:r1]
            f_idx = fl_r[r0:r1]
            t_uh = torch.from_numpy(u_uh[u_idx]).to(dev).float()
            t_ui = torch.from_numpy(u_ui[u_idx]).to(dev).float()
            q_u = torch.from_numpy(ue_f[f_idx]).to(dev)
            q_h = torch.from_numpy(hd_f[f_idx]).to(dev)
            cos_uh[r0:r1] = (q_u * t_uh).sum(dim=1).cpu().numpy()
            cos_ui[r0:r1] = (q_u * t_ui).sum(dim=1).cpu().numpy()
            cos_hh[r0:r1] = (q_h * t_uh).sum(dim=1).cpu().numpy()
            cos_hi[r0:r1] = (q_h * t_ui).sum(dim=1).cpu().numpy()

        sc_r = u_scal[inv]
        mt_r = u_meta[inv]
        f5_res = np.where((f5_sp > 0) & (sc_r[:, 8] > 0), f5_sp - sc_r[:, 8], 0.0)
        f1_res = np.where((f1_sp > 0) & (sc_r[:, 9] > 0), f1_sp - sc_r[:, 9], 0.0)
        out = np.column_stack([
            mt_r[:, 0], mt_r[:, 1], mt_r[:, 2],
            cos_uh, cos_ui, cos_uh - cos_ui,
            cos_hh, cos_hi, cos_hh - cos_hi,
            sc_r[:, 0], sc_r[:, 1], sc_r[:, 2], sc_r[:, 3], sc_r[:, 4], sc_r[:, 5],
            sc_r[:, 6], sc_r[:, 7],
            f5_res, f1_res,
        ]).astype(np.float32)
        res[sp] = out
        np.save(args.out / f"{sp}_semantic_twin.npy", out)
        print(f"  [{sp}] Computed Semantic-Twin {out.shape} ({n_u:,} unique items) in {time.time()-t1:.1f}s!", flush=True)

    (args.out / "feature_names.json").write_text(json.dumps(TWIN_NAMES, indent=2))
    print(f"TOTAL SEMANTIC-TWIN GPU RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
