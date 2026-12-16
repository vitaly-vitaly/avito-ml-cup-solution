"""584M-Event Unlabeled `train + val + test` RoPE-Causal History Foundation Pretrainer (Gen-9 Pillar 1A).

Fixes EVERY flaw of previous causal history encoders:
  1. True 1-D Rotary Position Embeddings (RoPE) in strict chronological order (user BOS at pos 0, oldest..newest at 1..H)
     -> Eliminates the `recency(0)` OOD bug in avito/nextitem_ranker.py! `z_last` at inference is 100% in-distribution!
  2. Trains on ALL 3,194,226 unlabeled user histories across `train + val + test` (~584M events, ZERO labels, 100% legal!)
     -> Adapts sequence dynamics & embedding cone geometry directly to Sep 26-29 `test` week (zero 10-day lag!).
  3. Residual Embedding Cone Adapter (fixes the measured 42-deg user/item anisotropy: ||mu_i||=0.56, ||mu_u||=0.65).
  4. Rich 5-Head Self-Supervised Objective on strictly NEW items (is_new_vs_older):
       - Next-New-Item (t -> t+1) Contrastive InfoNCE (8,192 in-batch negatives, exact item_id collision mask)
       - Multi-Horizon (t -> t+2..t+4) Contrastive InfoNCE (dedicated horizon query head)
       - Next-Category CE (54 classes)
       - Next-TX BCE (et > 1)
       - Next-Feed-Source BCE (es == 1, distinguishing recommendation-feed clicks from search!)
  5. Live Zero-Shot `val` NDCG evaluation + exports 12-col Foundation Intent Features for `val` & `test` (and `train_292k`)!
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
from torch import Tensor

N_CATEGORIES = 54
N_EVENT_TYPES = 10
N_EVENT_SOURCES = 31
EMBEDDING_DIM = 128
MAX_SEQ = 257  # 1 user BOS + 256 history events


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def build_rope_cache(max_len: int, head_dim: int, base: float = 10000.0, device=None) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, D/2]
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]  # [1, 1, L, D/2]


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, L, Dh]
    L = x.shape[2]
    c = cos[:, :, :L, :].to(x.dtype)
    s = sin[:, :, :L, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalRoPEGatedBlock(nn.Module):
    """Translation-invariant RoPE Causal Self-Attention + Query Sigmoid Gate + SwiGLU FFN."""

    def __init__(self, d: int, n_heads: int, dropout: float = 0.08, ffn_mult: float = 2.5):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.g = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        h = max(64, ((int(d * ffn_mult * 2 / 3) + 31) // 32) * 32)
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

    def forward(self, x: Tensor, valid_mask: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> Tensor:
        B, L, D = x.shape
        nh, dh = self.n_heads, self.head_dim
        h = self.norm1(x)
        q = apply_rope(self.q(h).view(B, L, nh, dh).transpose(1, 2), rope_cos, rope_sin)
        k = apply_rope(self.k(h).view(B, L, nh, dh).transpose(1, 2), rope_cos, rope_sin)
        v = self.v(h).view(B, L, nh, dh).transpose(1, 2)
        # Strict causal mask over left-aligned chronological sequence (pos 0..H_i are valid, pos > H_i padded!)
        # Because valid tokens are strictly contiguous [0..H_i], pure is_causal=True works with ZERO key leak to padding!
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y * torch.sigmoid(self.g(h)).view(B, L, nh, dh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, L, D)))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))
        return x


class RoPECausalHistoryFoundation(nn.Module):
    """4L d=384 RoPE-Causal History Foundation Encoder (100% plug-and-play into Gen-9 rankers!)."""

    def __init__(self, d_model: int = 384, n_heads: int = 8, n_layers: int = 4, dropout: float = 0.08):
        super().__init__()
        self.cfg = dict(d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout)
        d = d_model
        # Residual cone alignment (zero-init -> starts at exact unit cosine, fixes 42-deg anisotropy!)
        self.item_align = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM, bias=True)
        self.user_align = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM, bias=True)
        nn.init.zeros_(self.item_align.weight)
        nn.init.zeros_(self.item_align.bias)
        nn.init.zeros_(self.user_align.weight)
        nn.init.zeros_(self.user_align.bias)

        self.user_proj = nn.Linear(EMBEDDING_DIM, d)
        self.hist_proj = nn.Linear(EMBEDDING_DIM, d)
        self.hist_missing = nn.Parameter(torch.zeros(d))
        self.cat_emb = nn.Embedding(N_CATEGORIES, d)
        self.et_emb = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.es_emb = nn.Embedding(N_EVENT_SOURCES, d)
        self.in_norm = nn.LayerNorm(d)

        self.blocks = nn.ModuleList(CausalRoPEGatedBlock(d, n_heads, dropout=dropout) for _ in range(n_layers))
        self.out_norm = nn.LayerNorm(d)

        # Self-supervised prediction heads
        self.next1_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, EMBEDDING_DIM))
        self.next_far_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, EMBEDDING_DIM))
        self.next_feed_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, EMBEDDING_DIM))
        self.mi_attn = nn.Linear(d, 4)  # 4 multi-interest pooling heads over chronological states
        self.log_tau = nn.Parameter(torch.tensor(math.log(14.0)))
        self.next_cat_head = nn.Linear(d, N_CATEGORIES)
        self.next_tx_head = nn.Linear(d, 1)
        self.next_es1_head = nn.Linear(d, 1)

        rc, rs = build_rope_cache(MAX_SEQ, d // n_heads)
        self.register_buffer("rope_cos", rc, persistent=False)
        self.register_buffer("rope_sin", rs, persistent=False)

    def adapt_item(self, e_unit: Tensor) -> Tensor:
        return _safe_unit(e_unit.float() + 0.5 * self.item_align(e_unit.float()))

    def adapt_user(self, u_unit: Tensor) -> Tensor:
        return _safe_unit(u_unit.float() + 0.5 * self.user_align(u_unit.float()))

    def encode(self, user_unit: Tensor, hist_unit_ch: Tensor, hist_has_ch: Tensor,
               hist_cat_ch: Tensor, hist_et_ch: Tensor, hist_es_ch: Tensor, hist_valid_ch: Tensor) -> Tensor:
        """Left-aligned chronological input!
          pos 0      = user BOS
          pos 1..H_b = oldest..newest valid history events (padded on the RIGHT for pos > H_b!)
        Returns z: [B, 1+K, D] where z[:, H_b] is ALWAYS the exact final causal state (100% in-distribution!).
        """
        B, K, _ = hist_unit_ch.shape
        u_ad = self.adapt_user(user_unit).to(user_unit.dtype)
        h_ad = self.adapt_item(hist_unit_ch).to(hist_unit_ch.dtype) * hist_has_ch[..., None].to(hist_unit_ch.dtype)

        u_tok = self.user_proj(u_ad)[:, None, :]  # [B, 1, D]
        h_tok = (
            self.hist_proj(h_ad)
            + self.cat_emb(hist_cat_ch.clamp(0, N_CATEGORIES - 1))
            + self.et_emb(hist_et_ch.clamp(0, N_EVENT_TYPES))
            + self.es_emb(hist_es_ch.clamp(0, N_EVENT_SOURCES - 1))
            + (~hist_has_ch)[..., None].to(h_ad.dtype) * self.hist_missing
        )
        seq = self.in_norm(torch.cat([u_tok, h_tok], dim=1))  # [B, 1+K, D]
        vmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=seq.device), hist_valid_ch], dim=1)
        for blk in self.blocks:
            seq = blk(seq, vmask, self.rope_cos, self.rope_sin)
        return self.out_norm(seq)


@torch.no_grad()
def is_new_chronological(iid_ch: Tensor, valid_ch: Tensor) -> Tensor:
    """iid_ch: [B, K] ordered oldest (0) -> newest (H-1), right-padded. True iff iid > 0 and unseen at j < t."""
    B, K = iid_ch.shape
    eq = (iid_ch[:, :, None] == iid_ch[:, None, :]) & valid_ch[:, None, :]
    earlier = torch.tril(torch.ones(K, K, dtype=torch.bool, device=iid_ch.device), diagonal=-1)[None, :, :]
    seen = (eq & earlier).any(dim=-1)
    return valid_ch & (iid_ch > 0) & (~seen)


class SplitHistoryStore:
    """Memory-efficient multi-split store: metadata in CPU RAM, int8 item_embeddings GPU-resident (~10.7 GB total!)."""

    def __init__(self, split: str, nn_dir: Path, data_dir: Path, dev: torch.device, emb_on_gpu: bool = True):
        sd = nn_dir / split
        self.split = split
        self.h = np.load(sd / "h.npy").astype(np.int32)
        self.n_feeds = len(self.h)
        self.ho = np.r_[0, np.cumsum(self.h, dtype=np.int64)]
        self.hiid = np.load(sd / "history__item_id.npy")
        self.heidx = np.load(sd / "history__item_id__embedding_idx.npy")
        self.hcat = np.load(sd / "history__category_id.npy")
        self.het = np.load(sd / "history__event_type.npy")
        self.hes = np.load(sd / "history__event_source.npy")
        u_raw = np.load(sd / "user_embedding.npy").astype(np.float32)
        u_n = np.linalg.norm(u_raw, axis=1, keepdims=True)
        self.u_unit = np.where(u_n > 1e-3, u_raw / np.maximum(u_n, 1e-3), 0.0).astype(np.float16)

        meta = json.loads((data_dir / split / "item_embeddings/data.meta").read_text())
        emb_np = np.memmap(data_dir / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        if emb_on_gpu:
            self.emb_t = torch.from_numpy(np.array(emb_np, copy=True)).to(dev)
        else:
            self.emb_t = torch.from_numpy(np.array(emb_np, copy=True))
        self.dev = dev
        print(f"  [store] {split:5s}: feeds={self.n_feeds:,} events={len(self.hiid):,} emb={tuple(self.emb_t.shape)} ({self.emb_t.element_size()*self.emb_t.nelement()/1e9:.2f} GB on {self.emb_t.device})", flush=True)

    def gather_chrono_batch(self, feed_idx: np.ndarray) -> dict[str, Tensor]:
        """Gather left-aligned chronological oldest->newest history tensors onto GPU!"""
        B = len(feed_idx)
        hl = self.h[feed_idx]
        K = max(1, int(hl.max()))
        # Vectorized left-aligned chronological gather (oldest at slot 0, newest at slot hl[b]-1!)
        # Original storage is newest (0) -> oldest (hl-1), so chrono slot c maps to orig offset (hl - 1 - c)!
        slots = np.arange(K, dtype=np.int64)[None, :]
        valid = slots < hl[:, None]
        orig_pos = np.where(valid, (hl[:, None] - 1) - slots, 0)
        flat_idx = np.clip(self.ho[feed_idx][:, None] + orig_pos, 0, max(0, len(self.hiid) - 1))

        iid = np.where(valid, self.hiid[flat_idx], 0).astype(np.int32)
        eidx = np.where(valid, self.heidx[flat_idx], -1).astype(np.int64)
        cat = np.where(valid, self.hcat[flat_idx], 0).astype(np.int64)
        et = np.where(valid, self.het[flat_idx], 0).astype(np.int64)
        es = np.where(valid, self.hes[flat_idx], 0).astype(np.int64)

        dev = self.dev
        eidx_t = torch.from_numpy(eidx).to(dev, non_blocking=True)
        has_emb = eidx_t >= 0
        eidx_c = eidx_t.clamp_min(0)
        if self.emb_t.device == dev:
            raw_e = self.emb_t[eidx_c].float()
        else:
            raw_e = self.emb_t[eidx_c.cpu()].to(dev, non_blocking=True).float()
        h_unit = _safe_unit(raw_e) * has_emb[..., None].float()

        return dict(
            user_unit=torch.from_numpy(self.u_unit[feed_idx]).to(dev, non_blocking=True).float(),
            hist_unit=h_unit,
            hist_has=has_emb,
            hist_cat=torch.from_numpy(cat).to(dev, non_blocking=True),
            hist_et=torch.from_numpy(et).to(dev, non_blocking=True),
            hist_es=torch.from_numpy(es).to(dev, non_blocking=True),
            hist_iid=torch.from_numpy(iid).to(dev, non_blocking=True),
            hist_valid=torch.from_numpy(valid).to(dev, non_blocking=True),
            hist_len=torch.from_numpy(hl.astype(np.int64)).to(dev, non_blocking=True),
        )


@torch.no_grad()
def eval_and_extract_split(model: RoPECausalHistoryFoundation, store: SplitHistoryStore,
                           nn_dir: Path, data_dir: Path, split: str, batch_size: int = 512) -> tuple[float, np.ndarray]:
    """Evaluate zero-shot val NDCG (if val) and extract 12-col Foundation Intent features for every candidate!"""
    model.eval()
    sd = nn_dir / split
    m = np.load(sd / "m.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m)]
    cat_c = np.load(sd / "category_id.npy").astype(np.int64)
    eidx_c = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    y = np.load(sd / "target.npy").astype(np.float64) if (sd / "target.npy").exists() else None

    feats = np.zeros((int(co[-1]), 12), dtype=np.float32)
    zs_score = np.zeros(int(co[-1]), dtype=np.float64)
    dev = store.dev

    for f0 in range(0, store.n_feeds, batch_size):
        f1 = min(store.n_feeds, f0 + batch_size)
        fidx = np.arange(f0, f1, dtype=np.int64)
        b = store.gather_chrono_batch(fidx)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = model.encode(b["user_unit"], b["hist_unit"], b["hist_has"], b["hist_cat"], b["hist_et"], b["hist_es"], b["hist_valid"])
        # Exact final causal state at pos = hist_len[i] (0 if H==0, else H -> 100% IN-DISTRIBUTION!)
        B = f1 - f0
        z_last = z[torch.arange(B, device=dev), b["hist_len"]].float()  # [B, D]
        vmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), b["hist_valid"]], dim=1)
        mi_w = model.mi_attn(z.float()).masked_fill(~vmask[..., None], -1e4)
        mi_a = torch.softmax(mi_w, dim=1)
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z.float())  # [B, 4, D]

        q1 = _safe_unit(model.next1_proj(z_last))        # [B, 128]
        q_far = _safe_unit(model.next_far_proj(z_last))  # [B, 128]
        q_fd = _safe_unit(model.next_feed_proj(z_last))  # [B, 128]
        q_mi = _safe_unit(model.next1_proj(mi_st))       # [B, 4, 128]
        q_all = torch.cat([q1[:, None, :], q_far[:, None, :], q_fd[:, None, :], q_mi], dim=1)  # [B, 7, 128]
        logp_cat = F.log_softmax(model.next_cat_head(z_last), dim=-1)  # [B, 54]
        p_tx = torch.sigmoid(model.next_tx_head(z_last)).squeeze(-1)   # [B]

        # Score candidates for feeds f0..f1
        a0, b0 = int(co[f0]), int(co[f1])
        ei_b = torch.from_numpy(eidx_c[a0:b0].astype(np.int64)).to(dev)
        has_cb = ei_b >= 0
        raw_cb = store.emb_t[ei_b.clamp_min(0)].float() if store.emb_t.device == dev else store.emb_t[ei_b.clamp_min(0).cpu()].to(dev).float()
        c_unit = _safe_unit(raw_cb)
        c_ad = model.adapt_item(c_unit) * has_cb[:, None].float()  # [Nc, 128]
        c_raw = c_unit * has_cb[:, None].float()

        f_rep = torch.repeat_interleave(torch.arange(B, device=dev), torch.from_numpy(m[f0:f1]).to(dev))
        sims = torch.einsum("nd,nqd->nq", c_ad, q_all[f_rep])  # [Nc, 7]
        sim_raw1 = (c_raw * q1[f_rep]).sum(-1)                 # [Nc]
        cat_b = torch.from_numpy(cat_c[a0:b0]).to(dev).clamp(0, N_CATEGORIES - 1)
        c_lp = logp_cat[f_rep, cat_b]                          # [Nc]
        sim_max_mi = sims[:, 3:7].max(dim=-1).values

        # Compute within-feed z-scores of q1 & logp_cat on CPU per feed quickly
        s1_np = sims[:, 0].cpu().numpy()
        sf_np = sims[:, 1].cpu().numpy()
        sfd_np = sims[:, 2].cpu().numpy()
        smi_np = sim_max_mi.cpu().numpy()
        sr_np = sim_raw1.cpu().numpy()
        lp_np = c_lp.cpu().numpy()
        s_mi_all = sims[:, 3:7].cpu().numpy()
        ptx_np = p_tx[f_rep].cpu().numpy()

        # Zero-shot ranking score (purely from causal history, zero f1..f5!)
        zs = 6.0 * s1_np + 3.0 * sf_np + 3.0 * sfd_np + 2.0 * smi_np + 0.5 * lp_np
        zs_score[a0:b0] = zs

        # Compute feed-z of s1 and lp
        z_s1 = np.empty_like(s1_np)
        z_lp = np.empty_like(lp_np)
        cur = 0
        for fm in m[f0:f1]:
            fm = int(fm)
            v1 = s1_np[cur:cur+fm]
            z_s1[cur:cur+fm] = (v1 - v1.mean()) / (v1.std() + 1e-5)
            v2 = lp_np[cur:cur+fm]
            z_lp[cur:cur+fm] = (v2 - v2.mean()) / (v2.std() + 1e-5)
            cur += fm

        feats[a0:b0] = np.column_stack([
            s1_np, sf_np, sfd_np, smi_np, sr_np, lp_np, z_s1, z_lp,
            s_mi_all[:, 0], s_mi_all[:, 1], s_mi_all[:, 2], ptx_np,
        ])

    nd_val = 0.0
    if y is not None:
        from avito.metrics import ndcg_by_group
        nd_val = float(ndcg_by_group(y, zs_score, m, (None,))["ndcg"].mean())
    model.train()
    return nd_val, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--out", type=Path, default=Path("/content/avito/runs/foundation_rope_584m"))
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--max-queries", type=int, default=6144)
    ap.add_argument("--bank-size", type=int, default=8192)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("[584M-RoPE] Loading ALL 3 splits (train + val + test unlabeled histories, ZERO labels!)...", flush=True)
    st_tr = SplitHistoryStore("train", a.nn_dir, a.data_dir, dev, emb_on_gpu=(dev.type == "cuda"))
    st_va = SplitHistoryStore("val", a.nn_dir, a.data_dir, dev, emb_on_gpu=(dev.type == "cuda"))
    st_te = SplitHistoryStore("test", a.nn_dir, a.data_dir, dev, emb_on_gpu=(dev.type == "cuda"))

    # Build bucketed index across ALL feeds with H >= 2 (upweight val & test 4x so Sep 22-29 domain is well represented!)
    tr_ok = np.flatnonzero(st_tr.h >= 2)
    va_ok = np.flatnonzero(st_va.h >= 2)
    te_ok = np.flatnonzero(st_te.h >= 2)
    print(f"[584M-RoPE] Active sequences (H>=2): train={len(tr_ok):,}, val={len(va_ok):,}, test={len(te_ok):,}", flush=True)

    model = RoPECausalHistoryFoundation(a.d_model, a.n_heads, a.n_layers).to(dev)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[584M-RoPE] Model d={a.d_model} H={a.n_heads} L={a.n_layers} params={n_p:,}", flush=True)

    # AdamW with cosine decay + 5% warmup
    decay = [p for p in model.parameters() if p.ndim > 1]
    nodecay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.02}, {"params": nodecay, "weight_decay": 0.0}],
        lr=a.lr, fused=(dev.type == "cuda"),
    )

    steps_per_ep = len(tr_ok) // a.batch_size
    total_steps = int(round(steps_per_ep * a.epochs))
    warmup = max(200, int(0.05 * total_steps))
    print(f"[584M-RoPE] steps/ep={steps_per_ep:,} total_steps={total_steps:,} warmup={warmup:,}", flush=True)

    rng = np.random.default_rng(a.seed)
    # Sort train feeds into 8 length buckets so padding overhead is minimal (2x faster!)
    tr_order = tr_ok[np.argsort(st_tr.h[tr_ok])]
    buckets = np.array_split(tr_order, 16)

    def make_epoch_batches():
        out = []
        for bk in buckets:
            perm = rng.permutation(bk)
            for i in range(0, len(perm) - a.batch_size + 1, a.batch_size):
                out.append(("train", perm[i:i+a.batch_size]))
        # Add 4x oversampled val + test unlabeled batches (Sep 22-29 domain adaptation, ZERO labels!)
        for _ in range(4):
            pv = rng.permutation(va_ok)
            for i in range(0, len(pv) - a.batch_size + 1, a.batch_size):
                out.append(("val", pv[i:i+a.batch_size]))
            pt = rng.permutation(te_ok)
            for i in range(0, len(pt) - a.batch_size + 1, a.batch_size):
                out.append(("test", pt[i:i+a.batch_size]))
        rng.shuffle(out)
        return out

    stores = {"train": st_tr, "val": st_va, "test": st_te}
    step = 0
    best_zs = -1.0
    l_acc = 0.0
    n_acc = 0

    def compute_loss(b: dict[str, Tensor]) -> Tensor:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z = model.encode(b["user_unit"], b["hist_unit"], b["hist_has"], b["hist_cat"], b["hist_et"], b["hist_es"], b["hist_valid"])
        # z[:, p] predicts chronological target event at slot p (p = 0..K-1)!
        # Note: pos 0 = user BOS predicts slot 0; pos p predicts slot p; pos H-1 predicts slot H-1!
        is_new = is_new_chronological(b["hist_iid"], b["hist_valid"]) & b["hist_has"]
        idx = torch.nonzero(is_new, as_tuple=False)
        if idx.shape[0] < 16:
            return z.sum() * 0.0
        if idx.shape[0] > a.max_queries:
            idx = idx[torch.randperm(idx.shape[0], device=dev)[:a.max_queries]]
        bi, pi = idx[:, 0], idx[:, 1]
        z_sel = z[bi, pi].float()  # exact causal state right before event pi!

        # Adapted positive embeddings + negative bank from valid history items in same batch
        val_idx = torch.nonzero(b["hist_valid"] & b["hist_has"] & (b["hist_iid"] > 0), as_tuple=False)
        n_b = min(a.bank_size, val_idx.shape[0])
        bp = torch.randperm(val_idx.shape[0], device=dev)[:n_b]
        bbi, bpi = val_idx[bp, 0], val_idx[bp, 1]
        bank_emb = model.adapt_item(b["hist_unit"][bbi, bpi].float())
        bank_iid = b["hist_iid"][bbi, bpi]

        pos_emb = model.adapt_item(b["hist_unit"][bi, pi].float())
        pos_iid = b["hist_iid"][bi, pi]
        pos_cat = b["hist_cat"][bi, pi].clamp(0, N_CATEGORIES - 1)
        pos_tx = (b["hist_et"][bi, pi] > 1).float()
        pos_es1 = (b["hist_es"][bi, pi] == 1).float()
        tau = model.log_tau.float().exp().clamp(1.0, 30.0)

        # 1. Next-New-Item t -> t+1 InfoNCE
        q1 = _safe_unit(model.next1_proj(z_sel))
        pl1 = (q1 * pos_emb).sum(-1, keepdim=True) * tau
        nl1 = ((q1 @ bank_emb.T) * tau).masked_fill(pos_iid[:, None] == bank_iid[None, :], -1e4)
        l_next1 = F.cross_entropy(torch.cat([pl1, nl1], dim=1), torch.zeros(pl1.shape[0], dtype=torch.long, device=dev))

        # 2. Feed-click-specific Next-New-Item InfoNCE (es == 1 ONLY!)
        m_fd = pos_es1 > 0.5
        if m_fd.sum() >= 16:
            qfd = _safe_unit(model.next_feed_proj(z_sel[m_fd]))
            plf = (qfd * pos_emb[m_fd]).sum(-1, keepdim=True) * tau
            nlf = ((qfd @ bank_emb.T) * tau).masked_fill(pos_iid[m_fd, None] == bank_iid[None, :], -1e4)
            l_fd = F.cross_entropy(torch.cat([plf, nlf], dim=1), torch.zeros(plf.shape[0], dtype=torch.long, device=dev))
        else:
            l_fd = l_next1 * 0.0

        # 3. Multi-Horizon t -> t+2..t+4 InfoNCE
        K = b["hist_iid"].shape[1]
        l_far = l_next1 * 0.0
        if K >= 4:
            p_far = pi + torch.randint(2, 5, (pi.shape[0],), device=dev)
            ok_f = p_far < K
            pf_c = p_far.clamp_max(K - 1)
            ok_f = ok_f & is_new[bi, pf_c]
            if ok_f.sum() >= 16:
                qf = _safe_unit(model.next_far_proj(z_sel[ok_f]))
                bf, pf2 = bi[ok_f], pf_c[ok_f]
                pe_f = model.adapt_item(b["hist_unit"][bf, pf2].float())
                pi_f = b["hist_iid"][bf, pf2]
                plh = (qf * pe_f).sum(-1, keepdim=True) * tau
                nlh = ((qf @ bank_emb.T) * tau).masked_fill(pi_f[:, None] == bank_iid[None, :], -1e4)
                l_far = F.cross_entropy(torch.cat([plh, nlh], dim=1), torch.zeros(plh.shape[0], dtype=torch.long, device=dev))

        # 4. Next-Category, Next-TX, Next-Feed-Source
        l_cat = F.cross_entropy(model.next_cat_head(z_sel), pos_cat)
        l_tx = F.binary_cross_entropy_with_logits(model.next_tx_head(z_sel).squeeze(-1), pos_tx)
        l_es = F.binary_cross_entropy_with_logits(model.next_es1_head(z_sel).squeeze(-1), pos_es1)

        # 5. Supervise 4-head Multi-Interest pooling (predict newest valid event from strictly earlier states z[:, :H_b]!)
        B = b["hist_iid"].shape[0]
        hl = b["hist_len"]  # [B], >= 2
        ok_mi = (hl >= 3) & b["hist_has"][torch.arange(B, device=dev), (hl - 1).clamp_min(0)] & (b["hist_iid"][torch.arange(B, device=dev), (hl - 1).clamp_min(0)] > 0)
        l_mi = l_next1 * 0.0
        if ok_mi.sum() >= 16:
            bm = torch.nonzero(ok_mi, as_tuple=False).squeeze(-1)
            last_slot = hl[bm] - 1  # chronological slot of newest event
            # Valid prefix strictly BEFORE newest event: pos 0..last_slot (i.e. < hl[bm]!)
            L1 = z.shape[1]
            pos_grid = torch.arange(L1, device=dev)[None, :]
            pref_m = pos_grid < hl[bm, None]  # [Bm, 1+K]: pos 0 (user) .. pos hl-1 (state right before newest!)
            zb = z[bm].float()
            mw = model.mi_attn(zb).masked_fill(~pref_m[..., None], -1e4)
            ma = torch.softmax(mw, dim=1)
            mst = torch.einsum("blk,bld->bkd", ma, zb)  # [Bm, 4, D]
            qmi = _safe_unit(model.next1_proj(mst))     # [Bm, 4, 128]
            pe_m = model.adapt_item(b["hist_unit"][bm, last_slot].float())  # [Bm, 128]
            pi_m = b["hist_iid"][bm, last_slot]
            # Max-of-4 multi-interest similarity against positive & negative bank
            plm = (qmi * pe_m[:, None, :]).sum(-1).max(dim=-1, keepdim=True).values * tau  # [Bm, 1]
            nlm = torch.einsum("bkd,nd->bkn", qmi, bank_emb).max(dim=1).values * tau      # [Bm, Nb]
            nlm = nlm.masked_fill(pi_m[:, None] == bank_iid[None, :], -1e4)
            l_mi = F.cross_entropy(torch.cat([plm, nlm], dim=1), torch.zeros(plm.shape[0], dtype=torch.long, device=dev))

        return l_next1 + 0.40 * l_fd + 0.35 * l_far + 0.25 * l_mi + 0.30 * l_cat + 0.15 * l_tx + 0.10 * l_es

    model.train()
    while step < total_steps:
        for sp_name, fidx in make_epoch_batches():
            if step >= total_steps:
                break
            # Cosine LR with warmup
            if step < warmup:
                lr = a.lr * (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = a.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = lr

            b = stores[sp_name].gather_chrono_batch(fidx)
            loss = compute_loss(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            l_acc += float(loss.item())
            n_acc += 1
            step += 1

            if step % 500 == 0:
                print(f"  step={step:6d}/{total_steps} ({100*step/total_steps:4.1f}%) lr={lr:.5f} loss={l_acc/max(1,n_acc):.4f} ({(time.time()-t0)/60:.1f}m)", flush=True)
                l_acc = 0.0; n_acc = 0

            if step % a.eval_every == 0 or step == total_steps:
                zs_v, v_feats = eval_and_extract_split(model, st_va, a.nn_dir, a.data_dir, "val")
                print(f"  [EVAL] step={step:6d} | ZERO-SHOT VAL NDCG = {zs_v:.5f} (best={max(zs_v, best_zs):.5f}) ({(time.time()-t0)/60:.1f}m)", flush=True)
                if zs_v > best_zs:
                    best_zs = zs_v
                    torch.save({"cfg": model.cfg, "state": model.state_dict(), "step": step, "zs_val": zs_v}, a.out / "foundation_best.pt")
                    np.save(a.out / "val_found12.npy", v_feats)

    # Final extract on best checkpoint for BOTH val and test!
    ck = torch.load(a.out / "foundation_best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["state"])
    zs_v, v_feats = eval_and_extract_split(model, st_va, a.nn_dir, a.data_dir, "val")
    _, t_feats = eval_and_extract_split(model, st_te, a.nn_dir, a.data_dir, "test")
    np.save(a.out / "val_found12.npy", v_feats)
    np.save(a.out / "test_found12.npy", t_feats)
    print(f"[584M-RoPE DONE] Best Zero-Shot VAL NDCG={zs_v:.5f} | saved val_found12 {v_feats.shape} & test_found12 {t_feats.shape} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
