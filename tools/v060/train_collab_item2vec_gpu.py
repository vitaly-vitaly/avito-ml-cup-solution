#!/usr/bin/env python3
"""Dual-Space Behavioral-Content Metric Learning + Warm-ID Residual on 584M Events.

Pretrained strictly on UNLABELED train+val+test user history co-browsing transitions
(ZERO targets, Sep-29-fresh!):
  z_pure(item) = L2Norm(SwiGLU_MLP(e_content(item), cat_id))
  z_full(item) = L2Norm(z_pure(item) + alpha * W_id(delta_id[vocab(item)]))

Trained with:
  1. Global Symmetric In-Batch InfoNCE (B=4096 -> 4095 negatives, weighted by es==1/et==1)
  2. Intra-Category Conditional InfoNCE (contrasts positive next-item strictly against
     same-category in-batch items -> learns fine-grained within-category behavioral taste:
     price/brand/geo/quality clusters that raw content embeddings miss!)

Exports 12 zero-label behavioral similarity features:
  val_behav12.npy, test_behav12.npy + behav_encoder.pt + zero-shot val NDCG audit.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_IID = 111_320_000


def open_int8_memmap(emb_dir: Path) -> np.ndarray:
    meta = json.loads((emb_dir / "data.meta").read_text())
    return np.memmap(emb_dir / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


class BehavioralContentEncoder(nn.Module):
    """Inductive content->behavior projection (works on 100% cold items!) + warm-ID residual."""
    def __init__(self, d_in: int = 128, d_hid: int = 384, d_out: int = 128, n_cats: int = 128,
                 n_vocab: int = 1, d_id: int = 32, use_id: bool = True):
        super().__init__()
        self.d_out = d_out
        self.use_id = use_id and (n_vocab > 1)
        self.cat_emb = nn.Embedding(n_cats, 32)
        self.in_norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in + 32, d_hid * 2)
        self.fc2 = nn.Linear(d_hid, d_out)
        self.skip = nn.Linear(d_in, d_out, bias=False)
        self.out_norm = nn.LayerNorm(d_out)

        # Learnable global & intra-category InfoNCE log-temperatures
        self.logit_scale_glob = nn.Parameter(torch.tensor(math.log(14.0)))
        self.logit_scale_cat = nn.Parameter(torch.tensor(math.log(14.0)))

        if self.use_id:
            self.id_emb = nn.Embedding(n_vocab, d_id, padding_idx=0, sparse=True)
            nn.init.zeros_(self.id_emb.weight)
            self.id_proj = nn.Linear(d_id, d_out, bias=False)
            nn.init.normal_(self.id_proj.weight, std=0.05)
            self.id_scale = nn.Parameter(torch.tensor(0.25))
        else:
            self.id_emb = None
            self.id_proj = None
            self.id_scale = None

    def encode_pure(self, emb: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(emb)
        c = self.cat_emb(cat.clamp(0, self.cat_emb.num_embeddings - 1))
        h = self.fc1(torch.cat([x, c], dim=-1))
        h1, h2 = h.chunk(2, dim=-1)
        h = self.fc2(F.silu(h1) * h2) + self.skip(x)
        return F.normalize(self.out_norm(h), dim=-1)

    def encode_full(self, emb: torch.Tensor, cat: torch.Tensor, vid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        zp = self.encode_pure(emb, cat)
        if (not self.use_id) or (vid is None):
            return zp, zp
        m = (vid > 0).unsqueeze(-1).to(zp.dtype)
        # Keep sparse table in fp32 for SparseAdam stability
        z_id = self.id_proj(self.id_emb(vid).to(zp.dtype))
        zf = F.normalize(zp + self.id_scale.clamp(-1.0, 1.0) * z_id * m, dim=-1)
        return zf, zp


def intra_category_infonce(q: torch.Tensor, k: torch.Tensor, cat_k: torch.Tensor,
                           scale: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Contrast query i against ONLY in-batch keys sharing cat_k[i] (hard intra-cat negatives!)."""
    # q, k: [B, D] L2-normalized; cat_k: [B]
    B = q.size(0)
    logits = (q @ k.T) * scale  # [B, B]
    same = (cat_k.unsqueeze(1) == cat_k.unsqueeze(0))  # [B, B], diagonal is always True!
    n_same = same.sum(dim=1)  # [B]
    valid = n_same >= 4  # Need at least 3 intra-category negatives
    if not valid.any():
        return logits.new_zeros(())
    logits_v = logits[valid].masked_fill(~same[valid], -1e4)
    tgt_v = torch.arange(B, device=q.device)[valid]
    per_row = F.cross_entropy(logits_v, tgt_v, reduction="none")
    wv = w[valid]
    return (per_row * wv).sum() / wv.sum().clamp_min(1e-6)


class HistorySplitRaw:
    def __init__(self, split: str, nn_dir: Path, data_dir: Path):
        sd = nn_dir / split
        self.split = split
        self.h = np.load(sd / "h.npy").astype(np.int32)
        self.ho = np.r_[0, np.cumsum(self.h, dtype=np.int64)]
        self.hiid = np.load(sd / "history__item_id.npy", mmap_mode="r")
        self.heidx = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")
        self.hcat = np.load(sd / "history__category_id.npy", mmap_mode="r")
        self.het = np.load(sd / "history__event_type.npy", mmap_mode="r")
        self.hes = np.load(sd / "history__event_source.npy", mmap_mode="r")
        self.emb = open_int8_memmap(data_dir / split / "item_embeddings")
        self.valid_feeds = np.flatnonzero(self.h >= 2)


def build_warm_vocab(nn_dir: Path, min_cnt: int = 2) -> tuple[np.ndarray, int]:
    """Build O(1) lookup table iid -> vocab_id for eval items appearing >= min_cnt times in STRICT TRAIN histories."""
    t0 = time.time()
    cnt = np.zeros(MAX_IID, dtype=np.int32)
    eval_mask = np.zeros(MAX_IID, dtype=np.bool_)
    for sp in ("val", "test"):
        for fn in ("item_id.npy", "history__item_id.npy"):
            a = np.load(nn_dir / sp / fn, mmap_mode="r")
            eval_mask[a] = True
    th = np.load(nn_dir / "train/history__item_id.npy", mmap_mode="r")
    for i in range(0, len(th), 20_000_000):
        cnt += np.bincount(th[i:i + 20_000_000], minlength=MAX_IID).astype(np.int32)
    warm_iids = np.flatnonzero(eval_mask & (cnt >= min_cnt))
    del cnt, eval_mask
    lut = np.zeros(MAX_IID, dtype=np.int32)
    lut[warm_iids] = np.arange(1, len(warm_iids) + 1, dtype=np.int32)
    print(f"[behav] Built STRICT-TRAIN warm vocab: {len(warm_iids):,d} items (min_cnt={min_cnt}) in {time.time()-t0:.1f}s", flush=True)
    return lut, len(warm_iids) + 1


def sample_pair_batch(splits: list[HistorySplitRaw], probs: np.ndarray, lut: np.ndarray | None,
                      batch_size: int, rng: np.random.Generator, max_gap: int = 4):
    """Sample B co-browsing transitions (t_new, t_old) with 1 <= t_old-t_new <= max_gap, iid1 != iid2, valid emb.
    NOTE: artifacts/nn history arrays are stored NEWEST (0) -> OLDEST (hl-1)!
    """
    n_per = rng.multinomial(batch_size, probs)
    e1_l, c1_l, v1_l, e2_l, c2_l, v2_l, w_l = [], [], [], [], [], [], []
    for sp, nb in zip(splits, n_per):
        if nb <= 0:
            continue
        n_try = int(nb * 1.4) + 32
        fids = sp.valid_feeds[rng.integers(0, len(sp.valid_feeds), size=n_try)]
        hl = sp.h[fids]
        # Bias toward NEWEST end (index 0) via r_raw ** 1.5
        r_raw = rng.random(n_try)
        t_new = np.floor((hl - 1) * (r_raw ** 1.5)).astype(np.int64)
        gap = rng.integers(1, max_gap + 1, size=n_try)
        t_old = np.minimum(hl - 1, t_new + gap)
        base = sp.ho[fids]
        p_old = base + t_old
        p_new = base + t_new
        id1 = np.asarray(sp.hiid[p_old], dtype=np.int32)
        id2 = np.asarray(sp.hiid[p_new], dtype=np.int32)
        eidx1_all = np.asarray(sp.heidx[p_old], dtype=np.int64)
        eidx2_all = np.asarray(sp.heidx[p_new], dtype=np.int64)
        ok = (id1 != id2) & (eidx1_all >= 0) & (eidx2_all >= 0)
        if ok.sum() < nb:
            ok = (eidx1_all >= 0) & (eidx2_all >= 0)
        sel = np.flatnonzero(ok)[:nb]
        if len(sel) == 0:
            continue
        p1, p2, id1, id2 = p_old[sel], p_new[sel], id1[sel], id2[sel]
        eidx1, eidx2 = eidx1_all[sel], eidx2_all[sel]

        e1 = np.asarray(sp.emb[eidx1], dtype=np.float32) * (1.0 / 127.0)
        e2 = np.asarray(sp.emb[eidx2], dtype=np.float32) * (1.0 / 127.0)
        c1 = np.asarray(sp.hcat[p1], dtype=np.int64)
        c2 = np.asarray(sp.hcat[p2], dtype=np.int64)
        # Anti-leak discipline: ONLY update warm item_id residual delta_id from strictly-past TRAIN histories!
        # (Val/test histories train ONLY inductive f_content(e_item, cat) -> ZERO future test->val ID leak!)
        use_id_sp = (lut is not None) and (sp.split == "train")
        v1 = lut[id1] if use_id_sp else np.zeros(len(id1), dtype=np.int32)
        v2 = lut[id2] if use_id_sp else np.zeros(len(id2), dtype=np.int32)

        es2 = np.asarray(sp.hes[p2], dtype=np.int32)
        et2 = np.asarray(sp.het[p2], dtype=np.int32)
        # Upweight feed clicks (es==1) and strong actions (et==1) + closer gaps!
        g_sel = (t_old[sel] - t_new[sel]).astype(np.float32)
        w = (1.0 + 0.5 * (es2 == 1) + 0.5 * (et2 == 1)) / np.sqrt(g_sel.clip(1.0))

        e1_l.append(e1); c1_l.append(c1); v1_l.append(v1)
        e2_l.append(e2); c2_l.append(c2); v2_l.append(v2)
        w_l.append(w.astype(np.float32))

    return (
        np.concatenate(e1_l, 0), np.concatenate(c1_l, 0), np.concatenate(v1_l, 0),
        np.concatenate(e2_l, 0), np.concatenate(c2_l, 0), np.concatenate(v2_l, 0),
        np.concatenate(w_l, 0),
    )


@torch.no_grad()
def extract_behav12(model: BehavioralContentEncoder, split: str, nn_dir: Path, data_dir: Path,
                    lut: np.ndarray | None, dev: torch.device, batch_feeds: int = 256) -> np.ndarray:
    """Compute 12 behavioral similarity features per candidate on val/test."""
    model.eval()
    sd = nn_dir / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    n_feeds = len(m)
    n_cand = int(co[-1])

    ciid = np.load(sd / "item_id.npy")
    ceidx = np.load(sd / "item_id__embedding_idx.npy")
    ccat = np.load(sd / "category_id.npy")
    hiid = np.load(sd / "history__item_id.npy")
    heidx = np.load(sd / "history__item_id__embedding_idx.npy")
    hcat = np.load(sd / "history__category_id.npy")
    het = np.load(sd / "history__event_type.npy")
    hes = np.load(sd / "history__event_source.npy")
    emb = open_int8_memmap(data_dir / split / "item_embeddings")

    out = np.zeros((n_cand, 12), dtype=np.float32)

    # Encode all history events and candidate items in big GPU chunks first (super fast!)
    def encode_all(eidx_arr, cat_arr, iid_arr, bs=65536):
        N = len(eidx_arr)
        zf_out = np.zeros((N, model.d_out), dtype=np.float16)
        zp_out = np.zeros((N, model.d_out), dtype=np.float16)
        for s in range(0, N, bs):
            e = min(N, s + bs)
            ei = np.asarray(eidx_arr[s:e], dtype=np.int64)
            has = (ei >= 0)
            em_np = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32) * (1.0 / 127.0)
            em = torch.from_numpy(em_np).to(dev)
            ca = torch.from_numpy(np.asarray(cat_arr[s:e], dtype=np.int64)).to(dev)
            vi = torch.from_numpy(lut[iid_arr[s:e]].astype(np.int64)).to(dev) if lut is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                zf, zp = model.encode_full(em, ca, vi)
            hm = torch.from_numpy(has.astype(np.float32)).to(dev)[:, None]
            zf_out[s:e] = (zf.float() * hm).cpu().numpy().astype(np.float16)
            zp_out[s:e] = (zp.float() * hm).cpu().numpy().astype(np.float16)
        return zf_out, zp_out

    c_zf, c_zp = encode_all(ceidx, ccat, ciid)
    h_zf, h_zp = encode_all(heidx, hcat, hiid)

    # Per-feed feature extraction (NOTE: artifacts/nn history is NEWEST (0) -> OLDEST (K-1)!)
    for f in range(n_feeds):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        if cs == ce or hs == he:
            continue
        K = he - hs
        cf = c_zf[cs:ce].astype(np.float32)  # [M, D]
        cp = c_zp[cs:ce].astype(np.float32)
        hf = h_zf[hs:he].astype(np.float32)  # [K, D]
        hp = h_zp[hs:he].astype(np.float32)
        has_h = (heidx[hs:he] >= 0).astype(np.float32)
        if has_h.sum() < 0.5:
            continue

        S = cf @ hf.T  # [M, K], zero for missing-emb candidates or history slots
        rec = np.arange(K, dtype=np.float32)  # 0 = NEWEST, K-1 = OLDEST!
        w3 = np.exp(-rec / 2.0) * has_h; w3 /= max(1e-6, float(w3.sum()))
        w12 = np.exp(-rec / 6.0) * has_h; w12 /= max(1e-6, float(w12.sum()))
        w_all = has_h / max(1e-6, float(has_h.sum()))

        first_ok = int(np.argmax(has_h > 0.5))
        f0 = S[:, first_ok]
        f1 = S @ w3
        f2 = S @ w12
        f3 = S @ w_all

        es_m = ((hes[hs:he] == 1) & (has_h > 0.5)).astype(np.float32)
        f4 = (S @ (es_m / es_m.sum())) if es_m.sum() > 0 else f3
        et_m = ((het[hs:he] == 1) & (has_h > 0.5)).astype(np.float32)
        f5 = (S @ (et_m / et_m.sum())) if et_m.sum() > 0 else f3

        S_v = np.where(has_h[None, :] > 0.5, S, -2.0)
        f6 = np.where((ceidx[cs:ce] >= 0), S_v.max(axis=1), 0.0)
        n_ok = int(has_h.sum())
        if n_ok >= 3:
            f7 = np.where((ceidx[cs:ce] >= 0), np.partition(S_v, K - 3, axis=1)[:, -3:].mean(axis=1), 0.0)
        else:
            f7 = f3

        # Same-category max behavioral similarity
        same_c = (ccat[cs:ce, None] == hcat[None, hs:he]) & (has_h[None, :] > 0.5)
        if same_c.any():
            S_sc = np.where(same_c, S, -2.0)
            f8 = S_sc.max(axis=1)
            f8 = np.where(same_c.any(axis=1) & (ceidx[cs:ce] >= 0), f8, f2)
        else:
            f8 = f2

        # Pure inductive rec12 + warm-ID collaborative lift + within-feed centered
        hp_w12 = (hp.T @ w12)
        hp_w12 /= max(1e-6, float(np.linalg.norm(hp_w12)))
        f9 = cp @ hp_w12
        f10 = f2 - f9
        f11 = f2 - f2.mean()

        out[cs:ce, 0] = f0
        out[cs:ce, 1] = f1
        out[cs:ce, 2] = f2
        out[cs:ce, 3] = f3
        out[cs:ce, 4] = f4
        out[cs:ce, 5] = f5
        out[cs:ce, 6] = f6
        out[cs:ce, 7] = f7
        out[cs:ce, 8] = f8
        out[cs:ce, 9] = f9
        out[cs:ce, 10] = f10
        out[cs:ce, 11] = f11
    return out


def quick_val_ndcg(scores: np.ndarray, targets: np.ndarray, feed_sizes: np.ndarray) -> float:
    co = np.r_[0, np.cumsum(feed_sizes, dtype=np.int64)]
    tot, n = 0.0, 0
    for f in range(len(feed_sizes)):
        s, e = int(co[f]), int(co[f + 1])
        y = targets[s:e]
        p = int(y.sum())
        if p == 0:
            continue
        ord_idx = np.argsort(-scores[s:e], kind="mergesort")
        y_ord = y[ord_idx]
        dcg = float((y_ord / np.log2(np.arange(2, len(y) + 2, dtype=np.float64))).sum())
        idcg = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
        tot += dcg / idcg
        n += 1
    return tot / max(1, n)


def _unit_test():
    dev = torch.device("cpu")
    m = BehavioralContentEncoder(d_in=128, d_hid=128, d_out=64, n_cats=64, n_vocab=500, d_id=16, use_id=True).to(dev)
    dense_params = [p for n, p in m.named_parameters() if "id_emb" not in n]
    sparse_params = [m.id_emb.weight]
    opt_d = torch.optim.AdamW(dense_params, lr=1e-3, weight_decay=1e-2)
    opt_s = torch.optim.SparseAdam(sparse_params, lr=5e-3)
    B = 128
    e1 = torch.randn(B, 128); e2 = torch.randn(B, 128)
    c1 = torch.randint(0, 8, (B,)); c2 = torch.randint(0, 8, (B,))
    v1 = torch.randint(0, 500, (B,)); v2 = torch.randint(0, 500, (B,))
    w = torch.ones(B)
    zf1, zp1 = m.encode_full(e1, c1, v1)
    zf2, zp2 = m.encode_full(e2, c2, v2)
    sg = m.logit_scale_glob.exp().clamp(1.0, 50.0)
    sc = m.logit_scale_cat.exp().clamp(1.0, 50.0)
    tgt = torch.arange(B)
    lg = 0.5 * (F.cross_entropy((zf1 @ zf2.T) * sg, tgt) + F.cross_entropy((zf2 @ zf1.T) * sg, tgt))
    lc = 0.5 * (intra_category_infonce(zf1, zf2, c2, sc, w) + intra_category_infonce(zf2, zf1, c1, sc, w))
    lp = 0.5 * (F.cross_entropy((zp1 @ zp2.T) * sg, tgt) + F.cross_entropy((zp2 @ zp1.T) * sg, tgt))
    loss = 0.4 * lg + 0.4 * lc + 0.2 * lp
    opt_d.zero_grad(); opt_s.zero_grad()
    loss.backward()
    opt_d.step(); opt_s.step()
    assert torch.isfinite(loss).item() and m.id_emb.weight[0].abs().sum().item() == 0.0
    print(f"[UNIT-TEST OK] loss={loss.item():.4f} lg={lg.item():.4f} lc={lc.item():.4f} lp={lp.item():.4f} pad0=0.0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/behav_metric"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--d-hid", type=int, default=384)
    ap.add_argument("--d-out", type=int, default=128)
    ap.add_argument("--d-id", type=int, default=32)
    ap.add_argument("--min-cnt", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--id-lr", type=float, default=8e-3)
    ap.add_argument("--seed", type=int, default=601)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    lut, n_vocab = build_warm_vocab(a.nn_dir, min_cnt=a.min_cnt)
    sp_tr = HistorySplitRaw("train", a.nn_dir, a.data_dir)
    sp_va = HistorySplitRaw("val", a.nn_dir, a.data_dir)
    sp_te = HistorySplitRaw("test", a.nn_dir, a.data_dir)
    splits = [sp_tr, sp_va, sp_te]
    # Sample train 84%, val 6%, test 10% (oversampling fresh Sep-29 val+test histories gently!)
    probs = np.array([0.84, 0.06, 0.10], dtype=np.float64)

    model = BehavioralContentEncoder(
        d_in=128, d_hid=a.d_hid, d_out=a.d_out, n_cats=128,
        n_vocab=n_vocab, d_id=a.d_id, use_id=True,
    ).to(dev)
    dense_params = [p for n, p in model.named_parameters() if "id_emb" not in n]
    opt_d = torch.optim.AdamW(dense_params, lr=a.lr, weight_decay=1e-2)
    opt_s = torch.optim.SparseAdam([model.id_emb.weight], lr=a.id_lr)

    n_dense = sum(p.numel() for p in dense_params)
    print(f"[behav] dense={n_dense:,d} sparse_vocab={n_vocab:,d}x{a.d_id} | steps={a.steps} B={a.batch_size}", flush=True)

    use_bf16 = (dev.type == "cuda")
    t_log = time.time()
    ema_lg, ema_lc, ema_lp = 0.0, 0.0, 0.0
    for step in range(1, a.steps + 1):
        # Cosine schedule with 200-step warmup
        if step <= 200:
            lr_mult = step / 200.0
        else:
            prog = (step - 200) / max(1, a.steps - 200)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt_d.param_groups:
            g["lr"] = a.lr * lr_mult
        for g in opt_s.param_groups:
            g["lr"] = a.id_lr * lr_mult

        e1, c1, v1, e2, c2, v2, w = sample_pair_batch(splits, probs, lut, a.batch_size, rng)
        e1_g = torch.from_numpy(e1).to(dev, non_blocking=True)
        e2_g = torch.from_numpy(e2).to(dev, non_blocking=True)
        c1_g = torch.from_numpy(c1).to(dev, non_blocking=True)
        c2_g = torch.from_numpy(c2).to(dev, non_blocking=True)
        v1_g = torch.from_numpy(v1.astype(np.int64)).to(dev, non_blocking=True)
        v2_g = torch.from_numpy(v2.astype(np.int64)).to(dev, non_blocking=True)
        w_g = torch.from_numpy(w).to(dev, non_blocking=True)
        tgt = torch.arange(len(e1), device=dev)

        opt_d.zero_grad(set_to_none=True)
        opt_s.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            zf1, zp1 = model.encode_full(e1_g, c1_g, v1_g)
            zf2, zp2 = model.encode_full(e2_g, c2_g, v2_g)
            sg = model.logit_scale_glob.exp().clamp(1.0, 40.0)
            sc = model.logit_scale_cat.exp().clamp(1.0, 40.0)

            logits_f = (zf1 @ zf2.T) * sg
            l_g1 = (F.cross_entropy(logits_f, tgt, reduction="none") * w_g).sum() / w_g.sum()
            l_g2 = (F.cross_entropy(logits_f.T, tgt, reduction="none") * w_g).sum() / w_g.sum()
            lg = 0.5 * (l_g1 + l_g2)

            lc = 0.5 * (
                intra_category_infonce(zf1, zf2, c2_g, sc, w_g)
                + intra_category_infonce(zf2, zf1, c1_g, sc, w_g)
            )
            logits_p = (zp1 @ zp2.T) * sg
            lp = 0.5 * (F.cross_entropy(logits_p, tgt) + F.cross_entropy(logits_p.T, tgt))
            loss = 0.40 * lg + 0.40 * lc + 0.20 * lp

        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_params, 2.0)
        opt_d.step()
        opt_s.step()

        ema_lg = 0.95 * ema_lg + 0.05 * float(lg.item()) if step > 1 else float(lg.item())
        ema_lc = 0.95 * ema_lc + 0.05 * float(lc.item()) if step > 1 else float(lc.item())
        ema_lp = 0.95 * ema_lp + 0.05 * float(lp.item()) if step > 1 else float(lp.item())
        if step % 500 == 0 or step == 1 or step == a.steps:
            dt = time.time() - t_log
            t_log = time.time()
            print(f"  step {step:5d}/{a.steps} | glob={ema_lg:.4f} intra_cat={ema_lc:.4f} pure={ema_lp:.4f} "
                  f"scale_g={sg.item():.1f} scale_c={sc.item():.1f} id_sc={model.id_scale.item():.3f} | {dt:.1f}s", flush=True)

    # Export 12 zero-label behavioral features for val & test + zero-shot NDCG audit
    print("[behav] Extracting val_behav12.npy and test_behav12.npy...", flush=True)
    v_b12 = extract_behav12(model, "val", a.nn_dir, a.data_dir, lut, dev)
    t_b12 = extract_behav12(model, "test", a.nn_dir, a.data_dir, lut, dev)
    np.save(a.output / "val_behav12.npy", v_b12)
    np.save(a.output / "test_behav12.npy", t_b12)

    # Save inductive encoder (tiny, ~1 MB!) for Top-32 pairwise item-item similarity!
    pure_state = {k: v.cpu() for k, v in model.state_dict().items() if "id_emb" not in k}
    torch.save({"pure_state": pure_state, "d_hid": a.d_hid, "d_out": a.d_out}, a.output / "behav_pure_encoder.pt")

    val_y = np.load(a.nn_dir / "val/target.npy")
    val_m = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    names = ["last1", "rec3", "rec12", "all", "es1", "et1", "max", "top3", "samecat", "pure_rec12", "id_lift", "feed_rel"]
    res = {}
    for j, nm in enumerate(names):
        nd = quick_val_ndcg(v_b12[:, j], val_y, val_m)
        res[nm] = round(nd, 5)
        print(f"  [ZERO-SHOT VAL NDCG] behav_{nm:10s} = {nd:.5f}", flush=True)
    (a.output / "summary.json").write_text(json.dumps({"zero_shot_ndcg": res, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[behav] DONE in {time.time()-t0:.1f}s -> {a.output}", flush=True)


if __name__ == "__main__":
    main()
