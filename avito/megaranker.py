"""MegaRanker (Next-Gen SeqRanker v2): GPU-first Listwise Neural Ranker fixing every blind spot of L1..L6/M4..M9.

Key Breakthroughs over SeqRanker:
  1. Exact float32 f1..f5 + exact per-feature quantile knot embeddings [56, 64, 62, 64, 62] + linearized phi(f5)
  2. 6-channel pairwise candidate-candidate RichBiasBlock: [cos_cc, same_cat, same_f2, same_f1, df1, df5]
  3. Explicit 128-d Hadamard interaction tower: [ce, ce*u, ce-u, ce*h_dec90, ce*h_tx]
  4. 3-layer DCNv2 explicit cross network over ~110 rich tabular + history + rate-normalized pq_* + category-slate features
  5. In-network Strictly Causal 16-dim Global Signals (raw + within-feed standardized, with training feature dropout!)
  6. Supports 2-stage training:
       Stage 1: Full 3.1M feeds with Soft-NDCG + QuerySoftMax + pos_aux/pos_pair/pos_last + domain + EMA
       Stage 2: Direct listwise fine-tuning on ALL 533k randomized feeds (Soft-NDCG + QuerySoftMax + LambdaRank)
  7. Built-in fast GPU scoring of val, test, pos_heads, AND arbitrary train feed subsets (for Counter-Physics v7!).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.metrics import ndcg_by_group
from avito.seqrank import (
    Block,
    CrossAttention,
    N_CAT,
    N_SRC,
    N_TYPE,
    STAT_CUTOFFS,
    evaluate,
    feed_hash_fold,
    loss_fn,
    make_batches,
    pos_abs_loss,
    pos_last_loss,
    pos_loss,
    pos_pair_loss,
)

KNOT_MULT = (56.0, 64.0, 62.0, 64.0, 62.0)


class MegaSplit:
    """Flat arrays of one split with exact float32 f1..f5 and causal 16-dim global signals."""

    def __init__(self, root, data, name, f32_dir=None, g16_dir=None, mmap=False, gk26_dir=None):
        d = Path(root) / name
        load = lambda n: np.load(d / f"{n}.npy", mmap_mode="r" if mmap else None)
        self.name = name
        self.feed_id, self.timestamp = load("feed_id"), load("timestamp")
        self.m, self.h = np.asarray(load("m")), np.asarray(load("h"))
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.ho = np.r_[0, np.cumsum(self.h, dtype=np.int64)]
        self.user = load("user_embedding")

        # Exact float32 f1..f5 if f32_dir provided, else fallback to artifacts/nn float16
        if f32_dir is not None and (Path(f32_dir) / f"{name}_f1.npy").exists():
            fd = Path(f32_dir)
            self.f = [np.load(fd / f"{name}_{c}.npy", mmap_mode="r" if mmap else None) for c in ("f1", "f2", "f3", "f4", "f5")]
        else:
            self.f = [load(c) for c in ("f1", "f2", "f3", "f4", "f5")]

        # Strictly causal 16-dim global signals (float16)
        if g16_dir is not None and (Path(g16_dir) / f"{name}_g16.npy").exists():
            self.g16 = np.load(Path(g16_dir) / f"{name}_g16.npy", mmap_mode="r" if mmap else None)
        else:
            self.g16 = None

        # Strictly causal 26-dim Graph KNN v4 (RP3beta) + ev10 (float16)
        self.gk26 = None
        self.gk26_f2off = None
        if gk26_dir is not None:
            kd = Path(gk26_dir)
            if name == "train" and (kd / "train_292k_gk_ev.npy").exists():
                self.gk26 = np.load(kd / "train_292k_gk_ev.npy", mmap_mode="r")
                f292 = np.load(kd / "feeds_292k.npy")
                co292 = np.r_[0, np.cumsum(self.m[f292], dtype=np.int64)]
                f2off = np.full(len(self.m), -1, dtype=np.int64)
                f2off[f292] = co292[:-1]
                self.gk26_f2off = f2off
            elif (kd / f"{name}_gk_ev.npy").exists():
                self.gk26 = np.load(kd / f"{name}_gk_ev.npy", mmap_mode="r" if mmap else None)
                self.gk26_f2off = self.co[:-1]

        self.st = [load(n) for n in ("st_ic", "st_ip", "st_ucc", "st_ucp")] if (d / "st_ic.npy").exists() else None
        self.pq = [load(n) for n in ("pq_u", "pq_t1", "pq_tx")] if (d / "pq_win.npy").exists() else None
        if self.pq is not None:
            self.qgap, self.qwin = np.asarray(load("pq_gap")), np.asarray(load("pq_win"))
        self.cat, self.eidx = load("category_id"), load("item_id__embedding_idx")
        self.target = load("target") if (d / "target.npy").exists() else None
        self.pos = load("pos") if (d / "pos.npy").exists() else None
        self.dom = None
        self.heidx, self.hcat = load("history__item_id__embedding_idx"), load("history__category_id")
        self.htype, self.hsrc = load("history__event_type"), load("history__event_source")
        meta = json.loads((Path(data) / name / "item_embeddings/data.meta").read_text())
        self.emb = np.memmap(
            Path(data) / name / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"])
        )
        if not mmap and name == "train":
            self.emb = np.ascontiguousarray(self.emb)

    def __len__(self):
        return len(self.m)

    def batch(self, feeds, max_hist=256):
        feeds = np.asarray(feeds)
        B = len(feeds)
        m = self.m[feeds]
        h = np.minimum(self.h[feeds], max_hist)
        M, H = int(m.max()), max(int(h.max()), 1)

        ce = np.zeros((B, M, 128), np.int8)
        he = np.zeros((B, H, 128), np.int8)
        cf = np.zeros((B, M, 5), np.float32)
        ccat = np.zeros((B, M), np.int64)
        cmiss = np.zeros((B, M), np.float32)
        y = np.zeros((B, M), np.float32)
        hcat = np.zeros((B, H), np.int64)
        htype = np.zeros((B, H), np.int64)
        hsrc = np.zeros((B, H), np.int64)
        hmiss = np.zeros((B, H), np.float32)

        cmask = np.arange(M)[None] < m[:, None]
        r = (self.co[feeds][:, None] + np.arange(M)[None])[cmask]
        idx = np.asarray(self.eidx[r])
        e = self.emb[np.maximum(idx, 0)]
        e[idx < 0] = 0
        ce[cmask] = e
        cmiss[cmask] = idx < 0
        for k in range(5):
            cf[:, :, k][cmask] = self.f[k][r]
        ccat[cmask] = self.cat[r]

        extra = {}
        if self.g16 is not None:
            cg = np.zeros((B, M, 16), np.float32)
            cg[cmask] = np.nan_to_num(np.asarray(self.g16[r], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            extra["cg"] = torch.from_numpy(cg)
        if self.gk26 is not None:
            ck = np.zeros((B, M, 26), np.float32)
            offs = self.gk26_f2off[feeds]
            for bi in range(B):
                off = int(offs[bi])
                if off >= 0:
                    ml = int(m[bi])
                    ck[bi, :ml] = np.nan_to_num(np.asarray(self.gk26[off : off + ml], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            extra["ck"] = torch.from_numpy(ck)
        if self.st is not None:
            cs = np.zeros((B, M, 4), np.float32)
            for k in range(4):
                cs[:, :, k][cmask] = self.st[k][r]
            stage = np.searchsorted(STAT_CUTOFFS, np.asarray(self.timestamp[feeds]), side="right")
            extra["cs"] = torch.from_numpy(cs)
            extra["sdays"] = torch.from_numpy(np.array([0.0, 5.0, 10.0, 14.0], np.float32)[stage])
        if self.pq is not None:
            cq = np.zeros((B, M, 3), np.float32)
            for k in range(3):
                cq[:, :, k][cmask] = self.pq[k][r]
            extra["cq"] = torch.from_numpy(cq)
            extra["qwin"] = torch.from_numpy(np.maximum(self.qwin[feeds], 1.0).astype(np.float32))
            extra["qgw"] = torch.from_numpy(np.stack([self.qgap[feeds] / 10.0, self.qwin[feeds] / 14.0], 1).astype(np.float32))
        if self.target is not None:
            y[cmask] = self.target[r]
        if self.pos is not None:
            cpos = np.full((B, M), 1e6, np.float32)
            cpos[cmask] = self.pos[r]
            extra["cpos"] = torch.from_numpy(cpos)
        if self.dom is not None:
            extra["dom"] = torch.from_numpy(np.asarray(self.dom[feeds], np.float32))

        hmask = np.arange(H)[None] < h[:, None]
        if hmask.any():
            rh = (self.ho[feeds][:, None] + np.arange(H)[None])[hmask]
            idxh = np.asarray(self.heidx[rh])
            eh = self.emb[np.maximum(idxh, 0)]
            eh[idxh < 0] = 0
            he[hmask] = eh
            hmiss[hmask] = idxh < 0
            hcat[hmask] = self.hcat[rh]
            htype[hmask] = self.htype[rh]
            hsrc[hmask] = self.hsrc[rh]

        ts = np.asarray(self.timestamp[feeds]).astype(np.int64)
        hour = ((ts % 86400) / 3600.0).astype(np.float32)
        t = torch.from_numpy
        return dict(
            ce=t(ce), he=t(he), cf=t(cf), ccat=t(ccat), cmiss=t(cmiss), y=t(y),
            hcat=t(hcat), htype=t(htype), hsrc=t(hsrc), hmiss=t(hmiss),
            user=t(np.ascontiguousarray(self.user[feeds])), m=t(m.astype(np.int64)), h=t(h.astype(np.int64)),
            hour=t(hour), **extra,
        )


class MegaBatchData(torch.utils.data.Dataset):
    def __init__(self, split, batches, max_hist):
        self.split, self.batches, self.max_hist = split, batches, max_hist

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        out = self.split.batch(self.batches[i], self.max_hist)
        out["feeds"] = torch.from_numpy(self.batches[i].astype(np.int64))
        return out


def mega_loader(split, batches, max_hist, workers):
    return torch.utils.data.DataLoader(
        MegaBatchData(split, batches, max_hist), batch_size=None, shuffle=False, num_workers=workers,
        prefetch_factor=3 if workers else None, persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )


class DCNv2(nn.Module):
    def __init__(self, d, layers=3, rank=64, dropout=0.1):
        super().__init__()
        self.u = nn.ModuleList([nn.Linear(d, rank, bias=False) for _ in range(layers)])
        self.v = nn.ModuleList([nn.Linear(rank, d) for _ in range(layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x0):
        x = x0
        for u, v, ln in zip(self.u, self.v, self.ln):
            x = ln(x + self.drop(x0 * v(F.gelu(u(x)))))
        return x


class RichBiasBlock(nn.Module):
    """Self-attention over candidate set with 6-channel pairwise bias: [cos_cc, same_cat, same_f2, same_f1, df1, df5]."""

    def __init__(self, d, heads, dropout, n_pair=6):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.pair_w = nn.Parameter(torch.zeros(heads, n_pair))
        nn.init.normal_(self.pair_w, std=0.1)
        with torch.no_grad():
            self.pair_w[:, 0] = 1.0
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, pair_feats):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        bias = torch.einsum("bljp,hp->bhlj", pair_feats, self.pair_w)
        bias = bias.masked_fill(pad[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.n2(x)))


class MegaRanker(nn.Module):
    def __init__(
        self,
        d=320,
        heads=8,
        set_layers=4,
        hist_layers=2,
        dropout=0.10,
        max_hist=256,
        inter_cross=True,
        use_g16=True,
        g_drop=0.15,
        pos_aux=True,
        pos_pair=True,
        pos_last=True,
        domain=True,
        pal=False,
        phi_knots=None,
    ):
        super().__init__()
        self.cfg = dict(
            d=d, heads=heads, set_layers=set_layers, hist_layers=hist_layers, dropout=dropout,
            max_hist=max_hist, inter_cross=inter_cross, use_g16=use_g16, g_drop=g_drop,
            pos_aux=pos_aux, pos_pair=pos_pair, pos_last=pos_last, domain=domain, pal=pal,
        )
        self.use_g16 = use_g16
        self.g_drop = g_drop
        self.domain = domain
        if domain:
            self.dom_c, self.dom_u = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))

        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("dec90", torch.tensor(0.90 ** np.arange(max_hist), dtype=torch.float32))
        self.register_buffer("dec97", torch.tensor(0.97 ** np.arange(max_hist), dtype=torch.float32))

        self.item = nn.Linear(128, d)
        self.ccat = nn.Embedding(N_CAT, d)
        self.hcat = nn.Embedding(N_CAT, d)
        self.htype = nn.Embedding(N_TYPE, d)
        self.hsrc = nn.Embedding(N_SRC, d)
        self.hpos = nn.Embedding(max_hist, d)
        self.hmiss = nn.Parameter(torch.zeros(d))

        # Exact per-feature quantile knot embeddings [56, 64, 62, 64, 62]
        self.fbins = nn.ModuleList([nn.Embedding(68, d // 2) for _ in range(5)])
        self.fbin_proj = nn.Linear(5 * (d // 2), d)

        # Explicit 128-dim Hadamard interaction tower: [ce, ce*u, ce-u, ce*h_dec90, ce*h_tx] -> 640 -> d
        self.hadamard = nn.Sequential(
            nn.Linear(128 * 5, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.u_tok = nn.Linear(128 * 3, d)

        # Compute exact scalar count:
        # Base f(5) + f_phys(5) + cmiss(1) + ucos(1) + cenorm(1) + cos_h90/97/tx(3) = 16
        # Hist stats: max(all,8,32)(3) + per_type(11) + top5(5) + same_sim(1) + same_cnt_l(1) + same_share(1) + mean_sim(1) + att_lse/logpos/tx(3) = 26
        # Feed meta: log_m, log_h, hour_sin, hour_cos = 4
        # Stats (st_*): 4 rates + 4 ctrs + 2 has + 1 sdays = 11
        # Pop (pq_*): 3 rates + 2 ratios + 1 has + 1 share + 1 rank + 2 qgw = 10
        # Set graph + groups: top3_cc(3) + cnt_cc(3) + frac_cc(1) + mean_cc(1) + cat_share(1) + f2_share(1) + f1_share(1) = 11
        # Within-feed & within-cat ranks (7 core vars * 2 = 14) + cat_agg(4: cat_mf1, cat_xh1, cat_mucos, cat_xh1_diff) = 18
        # Global g16 (if use_g16): 16 raw + 16 feed-zscored + 1 has_stage = 33
        n_scalar = 16 + 26 + 4 + 11 + 10 + 11 + 18 + (33 if use_g16 else 0)
        self.scalar_in = nn.Sequential(nn.Linear(n_scalar, d), nn.LayerNorm(d), nn.GELU())
        self.dcn = DCNv2(d, layers=3, rank=64, dropout=dropout)

        self.in_norm = nn.LayerNorm(d)
        self.hist_blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(hist_layers)])
        self.cross1 = CrossAttention(d, heads, dropout)
        self.cross2 = CrossAttention(d, heads, dropout)
        self.mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

        self.set_blocks = nn.ModuleList([RichBiasBlock(d, heads, dropout, n_pair=6) for _ in range(set_layers)])
        self.inter = nn.ModuleList([CrossAttention(d, heads, dropout) for _ in range(set_layers if inter_cross else 0)])
        self.inter_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(set_layers if inter_cross else 0)])

        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.pos_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 + int(pos_pair) + int(pos_last))) if pos_aux else None
        self.pos_out = None
        self.pal = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 1)) if pal else None
        if pal:
            nn.init.zeros_(self.pal[2].weight)
            nn.init.zeros_(self.pal[2].bias)
        self.drop = nn.Dropout(dropout)

    def _to_phi(self, f5):
        xf = (f5 * 62.0).clamp(0.0, 61.999)
        k = xf.long()
        frac = xf - k.float()
        v = self.phi_knots[k] + frac * (self.phi_knots[k + 1] - self.phi_knots[k])
        return torch.where(f5 > 0.0, v, torch.full_like(v, -1.0))

    def forward(self, b):
        ce = F.normalize(b["ce"].float(), dim=-1)
        he = F.normalize(b["he"].float(), dim=-1)
        u = F.normalize(b["user"].float(), dim=-1)
        B, M, _ = ce.shape
        H = he.shape[1]
        dev = ce.device
        cpad = torch.arange(M, device=dev)[None] >= b["m"][:, None]
        cvalid = (~cpad).float()
        hpad = torch.arange(H, device=dev)[None] >= b["h"][:, None]
        hvalid = (~hpad).float()
        no_hist = (b["h"] == 0)[:, None]
        hpad_attn = hpad & ~no_hist
        h_ok = hvalid * (1.0 - b["hmiss"])

        # Pooled decayed & high-intent history centroids [B, 128]
        w90 = (self.dec90[:H][None, :] * h_ok)[..., None]
        w97 = (self.dec97[:H][None, :] * h_ok)[..., None]
        wtx = (self.dec97[:H][None, :] * h_ok * (b["htype"] > 1).float())[..., None]
        h90 = F.normalize((he * w90).sum(1), dim=-1)
        h97 = F.normalize((he * w97).sum(1), dim=-1)
        htx = F.normalize((he * wtx).sum(1), dim=-1)

        # Candidate-History similarities
        sim = ce @ he.transpose(1, 2)  # [B, M, H]
        same = ((b["ccat"][:, :, None] == b["hcat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * hvalid[:, None]
        simm = sim - (1.0 - hvalid)[:, None] * 2.0 - b["hmiss"][:, None] * 2.0

        cf = b["cf"].float()
        f1, f2, f3, f4, f5 = cf.unbind(-1)
        phi5 = self._to_phi(f5)
        f_phys = torch.stack([
            phi5,
            (f5 == 0.0).float(),
            ((f5 - 1.0 / 62.0).abs() < 1e-5).float(),
            ((f5 - 61.0 / 62.0).abs() < 1e-5).float(),
            (f2 == 0.0).float(),
        ], dim=-1)

        ucos = (ce @ u[:, :, None])  # [B, M, 1]
        ce_norm = b["ce"].float().norm(dim=-1, keepdim=True) / 400.0
        cos_h90 = (ce @ h90[:, :, None])
        cos_h97 = (ce @ h97[:, :, None])
        cos_htx = (ce @ htx[:, :, None])
        feats = [cf, f_phys, b["cmiss"][..., None], ucos, ce_norm, cos_h90, cos_h97, cos_htx]

        hcount = b["h"].clamp(min=1).float()[:, None, None]
        hmax1 = simm.amax(-1, keepdim=True).clamp(min=-1)
        feats += [
            hmax1,
            simm[:, :, : min(8, H)].amax(-1, keepdim=True).clamp(min=-1),
            simm[:, :, : min(32, H)].amax(-1, keepdim=True).clamp(min=-1),
        ]
        type_hot = F.one_hot(b["htype"], N_TYPE).float() * hvalid[..., None]
        per_type = (simm[:, :, None, :] - (1.0 - type_hot.transpose(1, 2))[:, None] * 2.0).amax(-1).clamp(min=-1)
        k_top = min(5, H)
        top5 = F.pad(simm.topk(k_top, dim=-1).values.clamp(min=-1), (0, 5 - k_top), value=-1.0)
        same_sim = (simm - (1.0 - same) * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        same_cnt = same.sum(-1, keepdim=True)

        # Softmax-attention history readout (beta=8)
        att_logits = (simm * 8.0).masked_fill(hpad_attn[:, None, :], -1e4)
        att_p = att_logits.softmax(-1) * h_ok[:, None, :]
        att_p = att_p / att_p.sum(-1, keepdim=True).clamp(min=1e-6)
        att_lse = torch.logsumexp(att_logits, dim=-1, keepdim=True).clamp(min=-10.0) / 8.0
        hpos_l = torch.log1p(torch.arange(H, device=dev, dtype=torch.float32))[None, None, :]
        att_logpos = (att_p * hpos_l).sum(-1, keepdim=True) / 5.5
        att_tx = (att_p * (b["htype"] > 1).float()[:, None, :]).sum(-1, keepdim=True)

        feats += [
            per_type, top5, same_sim, torch.log1p(same_cnt) / 5.0, same_cnt / hcount,
            (sim * hvalid[:, None]).sum(-1, keepdim=True) / hcount,
            att_lse, att_logpos, att_tx,
        ]

        ones = torch.ones(B, M, 1, device=dev)
        hr_rad = b["hour"] * (2.0 * math.pi / 24.0)
        feats += [
            ones * (b["m"].float().log()[:, None, None] / 5.0),
            ones * (torch.log1p(b["h"].float())[:, None, None] / 5.0),
            ones * hr_rad.sin()[:, None, None],
            ones * hr_rad.cos()[:, None, None],
        ]

        # Rate-normalized st_*
        days = b["sdays"].clamp(min=1.0)[:, None, None] / 5.0
        cnt_s = torch.expm1(b["cs"])
        ic, ip, uc, up = cnt_s.unbind(-1)
        feats += [
            torch.log1p(cnt_s / days) / 5.0,
            ((ip + 0.1) / (ic + 5.0))[..., None] * 10.0,
            ((ip + 1.0) / (ic + 50.0))[..., None] * 10.0,
            ((up + 0.1) / (uc + 5.0))[..., None] * 10.0,
            ((up + 1.0) / (uc + 50.0))[..., None] * 10.0,
            (ic > 0).float()[..., None],
            (uc > 0).float()[..., None],
            ones * (b["sdays"][:, None, None] / 14.0),
        ]

        # Rate-normalized pq_* (fixes train pq_win=2..12 vs val/test pq_win=14 mismatch!)
        qwin = b["qwin"][:, None, None]
        cq_raw = torch.expm1(b["cq"])
        pu, p1, px = cq_raw.unbind(-1)
        cq_rate = torch.log1p(cq_raw / qwin) / 5.0
        below_pu = ((pu[:, None, :] < pu[:, :, None]).float() * cvalid[:, None]).sum(-1) / (b["m"].float() - 1).clamp(min=1)[:, None]
        feats += [
            cq_rate,
            (p1 / (pu + 5.0))[..., None],
            (px / (pu + 5.0))[..., None],
            (pu > 0).float()[..., None],
            (pu / (pu.sum(-1, keepdim=True) + 1.0))[..., None] * 10.0,
            below_pu[..., None],
            b["qgw"][:, None, :].expand(-1, M, -1),
        ]

        # Candidate-candidate graph & exact f1/f2/cat groups
        eye = torch.eye(M, device=dev)[None]
        vm = cvalid[:, :, None] * cvalid[:, None, :] * (1.0 - eye)
        others = (b["m"].float() - 1).clamp(min=1)[:, None, None]
        cc = (ce @ ce.transpose(1, 2)) * vm
        csame = ((b["ccat"][:, :, None] == b["ccat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * vm
        sf2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-6) & (f2[:, :, None] > 0)).float() * vm
        sf1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-6).float() * vm

        ccm = cc - (1.0 - cvalid[:, None] * (1.0 - eye)) * 2.0 - b["cmiss"][:, None] * 2.0
        k3 = min(3, M)
        top3_cc = F.pad(ccm.topk(k3, dim=-1).values.clamp(min=-1), (0, 3 - k3), value=-1.0)
        cnt_cc = (ccm[..., None] > ccm.new_tensor([0.5, 0.7, 0.9])).float().sum(-2)
        feats += [
            top3_cc, torch.log1p(cnt_cc) / 5.0, cnt_cc[..., :1] / others, cc.sum(-1, keepdim=True) / others,
            csame.sum(-1, keepdim=True) / others, sf2.sum(-1, keepdim=True) / others, sf1.sum(-1, keepdim=True) / others,
        ]

        # Within-feed & within-category relative ranks + category-aggregated slate quality
        vals7 = torch.cat([cf, ucos, hmax1], dim=-1)  # 7 cols
        lower = (vals7[:, None, :, :] < vals7[:, :, None, :]).float()
        csame_incl = csame + eye * cvalid[:, :, None]
        cat_cnt = csame_incl.sum(-1, keepdim=True).clamp(min=1.0)
        cat_mf1 = (csame_incl * f1[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mucos = (csame_incl * ucos[:, None, :, 0]).sum(-1, keepdim=True) / cat_cnt
        h1_2d = hmax1.squeeze(-1)
        cat_xh1 = (h1_2d[:, None, :] - (1.0 - csame_incl) * 2.0).amax(-1, keepdim=True).clamp(min=-1.0)
        feed_xh1 = (h1_2d - (1.0 - cvalid) * 2.0).amax(-1, keepdim=True)[:, :, None]
        feats += [
            (lower * cvalid[:, None, :, None]).sum(2) / others,
            (lower * csame[..., None]).sum(2) / csame.sum(-1, keepdim=True).clamp(min=1.0),
            cat_mf1, cat_xh1, cat_mucos, cat_xh1 - feed_xh1,
        ]

        # Causal 16-dim global signals (raw + within-feed z-scored, with training dropout!)
        if self.use_g16:
            cg = b["cg"] if "cg" in b else torch.zeros(B, M, 16, device=dev)
            keep_g = (torch.rand(B, 1, 1, device=dev) >= self.g_drop).float() if (self.training and self.g_drop > 0.0) else torch.ones(B, 1, 1, device=dev)
            cg = cg * keep_g
            cg_m = (cg * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_v = (((cg - cg_m) ** 2) * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_z = ((cg - cg_m) / (cg_v.sqrt() + 0.05)).clamp(-4.0, 4.0) * cvalid[..., None]
            has_stage = ones * (b["sdays"][:, None, None] > 0.5).float() * keep_g
            feats += [cg.clamp(-6.0, 6.0), cg_z, has_stage]

        scalars = torch.cat(feats, dim=-1)
        h_num = self.dcn(self.scalar_in(scalars))

        # Exact knot embeddings
        bins = (cf * self.knot_mult).round().long().clamp(0, 67)
        h_bin = self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))

        # Explicit 128-dim Hadamard interaction tower!
        h_had = self.hadamard(torch.cat([
            ce,
            ce * u[:, None, :],
            ce - u[:, None, :],
            ce * h90[:, None, :],
            ce * htx[:, None, :],
        ], dim=-1))

        c = self.in_norm(self.item(ce) + self.ccat(b["ccat"]) + h_num + h_bin + h_had)

        # History encoder
        t = (
            self.item(he) + self.hcat(b["hcat"]) + self.htype(b["htype"])
            + self.hsrc(b["hsrc"]) + self.hpos(torch.arange(H, device=dev))[None]
            + b["hmiss"][..., None] * self.hmiss
        )
        for blk in self.hist_blocks:
            t = blk(t, hpad_attn)

        has_hist = (~no_hist).float()[:, :, None]
        c = c + self.drop(self.cross1(c, t, sim, same, hpad_attn)) * has_hist
        c = c + self.drop(self.cross2(c, t, sim, same, hpad_attn)) * has_hist
        c = c + self.mix(c)

        uu = self.u_tok(torch.cat([u, h90, htx], dim=-1))
        if self.domain:
            dom = b["dom"].to(c.dtype) if "dom" in b else torch.ones(B, device=dev, dtype=c.dtype)
            c = c + dom[:, None, None] * self.dom_c
            uu = uu + dom[:, None] * self.dom_u

        # 6-channel pairwise candidate attention bias [B, M, M, 6]
        df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-1.0, 1.0) * vm
        df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0) * vm
        pair_c = torch.stack([cc, csame, sf2, sf1, df1, df5], dim=-1)
        pair_full = F.pad(pair_c, (0, 0, 1, 0, 1, 0), value=0.0)

        x = torch.cat([uu[:, None], c], dim=1)
        pad = F.pad(cpad, (1, 0), value=False)
        for li, blk in enumerate(self.set_blocks):
            x = blk(x, pad, pair_full)
            if len(self.inter):
                upd = self.drop(self.inter[li](self.inter_norm[li](x[:, 1:]), t, sim, same, hpad_attn)) * has_hist
                x = torch.cat([x[:, :1], x[:, 1:] + upd], dim=1)

        out = x[:, 1:].float()
        if self.pos_head is not None:
            with torch.autocast(device_type=out.device.type, enabled=False):
                self.pos_out = self.pos_head(out)
        with torch.autocast(device_type=out.device.type, enabled=False):
            logits = self.head(out).squeeze(-1)
            if self.pal is not None and self.training and "cpos" in b:
                prank = b["cpos"].argsort(-1).argsort(-1).float()
                mm1 = (b["m"].float() - 1).clamp(min=1)[:, None]
                praw = b["cpos"].clamp(max=1000.0)
                pf = torch.stack([(prank / mm1).clamp(max=1.0), torch.log1p(prank) / 5.0, torch.log1p(praw) / 5.0,
                                  (mm1 - prank).clamp(min=0).add(1).log() / 5.0, (mm1 + 1).log().expand_as(prank) / 5.0], -1)
                logits = logits + self.pal(pf).squeeze(-1)
            return logits, cpad


def to_device(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()} if dev.type != "cpu" else b


def run_mega(model, b, with_pad=False):
    if next(model.parameters()).device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, cpad = model(b)
        logits = logits.float()
    else:
        logits, cpad = model(b)
    return (logits, cpad) if with_pad else logits


@torch.inference_mode()
def predict_mega(model, split, feeds, budget, workers, max_hist, return_pos=False):
    model.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    pos_arr = np.zeros((int(split.co[-1]), 5), np.float32) if (return_pos and model.pos_head is not None) else None
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    dev = next(model.parameters()).device
    for b in mega_loader(split, batches, max_hist, workers):
        feeds_b = b.pop("feeds").numpy()
        logits = run_mega(model, to_device(b, dev)).float().cpu().numpy()
        p_out = model.pos_out.float().cpu().numpy() if pos_arr is not None else None
        for row, feed in enumerate(feeds_b):
            sl = slice(split.co[feed], split.co[feed + 1])
            scores[sl] = logits[row, : split.m[feed]]
            if pos_arr is not None:
                pos_arr[sl, : p_out.shape[-1]] = p_out[row, : split.m[feed]]
    return (scores, pos_arr) if return_pos else scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="artifacts/nn")
    p.add_argument("--data", default="data/competition")
    p.add_argument("--f32-dir", default="/data/avito_v042/f32")
    p.add_argument("--g16-dir", default="/data/avito_v042/global16")
    p.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--epochs", type=float, default=1.5)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--d", type=int, default=320)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--set-layers", type=int, default=4)
    p.add_argument("--hist-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--max-hist", type=int, default=256)
    p.add_argument("--inter-cross", type=int, default=1)
    p.add_argument("--use-g16", type=int, default=1)
    p.add_argument("--g-drop", type=float, default=0.15)
    p.add_argument("--bce", type=float, default=1.0)
    p.add_argument("--soft-target", type=int, default=1)
    p.add_argument("--listwise", type=float, default=0.05)
    p.add_argument("--lambda-w", type=float, default=0.02)
    p.add_argument("--pos-aux", type=float, default=0.25)
    p.add_argument("--pos-pair", type=float, default=1.0)
    p.add_argument("--pos-last", type=float, default=0.2)
    p.add_argument("--domain", default="artifacts/random_feeds/train_adv.npy")
    p.add_argument("--pal", type=int, default=0)
    p.add_argument("--min-adv", type=float, default=-1.0, help="If >=0, train ONLY on feeds with train_adv >= min_adv (e.g. 0.5 for 533k random fine-tune!)")
    p.add_argument("--min-ts", type=int, default=0)
    p.add_argument("--ema", type=float, default=0.9998)
    p.add_argument("--eval-every", type=int, default=8000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--predict-feeds", type=Path, help="Optional npy of train feed indices to score with best checkpoint")
    p.add_argument("--predict-out", type=Path)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if Path(a.phi_npz).exists() else None
    val = MegaSplit(a.root, a.data, "val", a.f32_dir, a.g16_dir, mmap=False)
    val_feeds = np.arange(len(val))

    if a.init and a.init.exists():
        ck = torch.load(a.init, weights_only=True, map_location="cpu")
        cfg = dict(ck["cfg"])
        model = MegaRanker(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=False)
        print(f"Loaded checkpoint {a.init}", flush=True)
    else:
        model = MegaRanker(
            d=a.d, heads=a.heads, set_layers=a.set_layers, hist_layers=a.hist_layers,
            dropout=a.dropout, max_hist=a.max_hist, inter_cross=bool(a.inter_cross),
            use_g16=bool(a.use_g16), g_drop=a.g_drop, pos_aux=(a.pos_aux > 0),
            pos_pair=(a.pos_pair > 0), pos_last=(a.pos_last > 0), domain=bool(a.domain),
            pal=bool(a.pal), phi_knots=phi_knots,
        ).to(dev)

    print(f"MegaRanker params: {sum(x.numel() for x in model.parameters()):,} on {dev}", flush=True)

    if a.predict_only:
        if a.predict_feeds is not None:
            tr = MegaSplit(a.root, a.data, "train", a.f32_dir, a.g16_dir, mmap=True)
            feeds = np.load(a.predict_feeds)
            sc = predict_mega(model, tr, feeds, a.budget * 2, a.workers, a.max_hist)
            rows = np.concatenate([np.arange(tr.co[f], tr.co[f + 1]) for f in feeds])
            out_p = a.predict_out or (a.output / "train_subset_scores.npy")
            np.save(out_p, sc[rows])
            print(f"Saved {len(rows):,} train subset scores to {out_p}", flush=True)
            return
        vsc, vpos = predict_mega(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist, return_pos=True)
        print(f"VAL NDCG: {evaluate(val, vsc, val_feeds):.6f}", flush=True)
        np.save(a.output / "val_scores.npy", vsc)
        if vpos is not None:
            np.save(a.output / "val_pos.npy", vpos)
        if a.predict_test:
            te = MegaSplit(a.root, a.data, "test", a.f32_dir, a.g16_dir, mmap=False)
            tsc, tpos = predict_mega(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist, return_pos=True)
            np.save(a.output / "test_scores.npy", tsc)
            if tpos is not None:
                np.save(a.output / "test_pos.npy", tpos)
            print("Saved test_scores.npy & test_pos.npy", flush=True)
        return

    train = MegaSplit(a.root, a.data, "train", a.f32_dir, a.g16_dir, mmap=True)
    train_feeds = np.arange(len(train))
    adv = np.load(a.domain) if a.domain and Path(a.domain).exists() else None
    if adv is not None:
        train.dom = adv
    if a.min_adv >= 0.0 and adv is not None:
        train_feeds = train_feeds[adv[train_feeds] >= a.min_adv]
    if a.min_ts > 0:
        train_feeds = train_feeds[np.asarray(train.timestamp[train_feeds]) >= a.min_ts]
    print(f"Training on {len(train_feeds):,} train feeds for {a.epochs} epochs (lr={a.lr}, budget={a.budget})", flush=True)

    decay = [x for x in model.parameters() if x.ndim > 1]
    rest = [x for x in model.parameters() if x.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr)

    ep_batches = len(make_batches(train.m, train_feeds, a.budget, rng, shuffle=True))
    total_steps = max(1, int(round(ep_batches * a.epochs)))
    warm = min(1000, max(100, total_steps // 15))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps))
    )
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()} if a.ema > 0 else None

    best_nd, best_state = -1.0, None
    step, t0 = 0, time.time()
    n_ep = int(math.ceil(a.epochs))

    def eval_now(tag):
        nonlocal best_nd, best_state
        bak = None
        if ema is not None:
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(bak[k].dtype) for k, v in ema.items()})
        vsc = predict_mega(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist)
        nd = evaluate(val, vsc, val_feeds)
        print(f"  [{tag} step {step}/{total_steps} | {time.time()-t0:.0f}s] VAL NDCG = {nd:.6f} (best={max(best_nd, nd):.6f})", flush=True)
        if nd > best_nd:
            best_nd = nd
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"cfg": model.cfg, "state": best_state, "val_ndcg": best_nd, "step": step}, a.output / "best.pt")
            np.save(a.output / "val_scores.npy", vsc)
        if bak is not None:
            model.load_state_dict(bak)
        model.train()

    for ep in range(n_ep):
        batches = make_batches(train.m, train_feeds, a.budget, rng, shuffle=True)
        model.train()
        rl, nl = 0.0, 0
        for b in mega_loader(train, batches, a.max_hist, a.workers):
            b.pop("feeds")
            b = to_device(b, dev)
            logits, cpad = run_mega(model, b, with_pad=True)
            loss = loss_fn(logits, b["y"], cpad, a.bce, a.listwise, lam_w=a.lambda_w, soft=bool(a.soft_target))
            if model.pos_head is not None and a.pos_aux > 0 and "cpos" in b:
                fw = (1.0 - b["dom"]).clamp(min=0.0) if "dom" in b else None
                pl, _, _ = pos_loss(model.pos_out, b["cpos"], cpad, b["m"], fw=fw)
                loss = loss + a.pos_aux * pl
                if a.pos_pair > 0:
                    loss = loss + a.pos_aux * a.pos_pair * pos_pair_loss(model.pos_out, b["cpos"], cpad, fw=fw)
                if a.pos_last > 0 and model.pos_out.shape[-1] >= 5:
                    loss = loss + a.pos_aux * a.pos_last * pos_last_loss(model.pos_out[..., 4], b["cpos"], cpad, b["m"], fw=fw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if ema is not None:
                d_ema = min(a.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                        else:
                            ema[k].copy_(v)
            rl += float(loss.detach())
            nl += 1
            step += 1
            if step % 500 == 0:
                print(f"  ep {ep+1} step {step}/{total_steps} loss={rl/nl:.5f} lr={sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)
                rl, nl = 0.0, 0
            if step % a.eval_every == 0:
                eval_now(f"ep{ep+1}")
            if step >= total_steps:
                break
        eval_now(f"end_ep{ep+1}")
        if step >= total_steps:
            break

    # Final best-checkpoint prediction for val (with pos_head) & test
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    vsc, vpos = predict_mega(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist, return_pos=True)
    np.save(a.output / "val_scores.npy", vsc)
    if vpos is not None:
        np.save(a.output / "val_pos.npy", vpos)
    print(f"FINAL BEST VAL NDCG = {evaluate(val, vsc, val_feeds):.6f}", flush=True)

    if a.predict_test:
        te = MegaSplit(a.root, a.data, "test", a.f32_dir, a.g16_dir, mmap=False)
        tsc, tpos = predict_mega(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist, return_pos=True)
        np.save(a.output / "test_scores.npy", tsc)
        if tpos is not None:
            np.save(a.output / "test_pos.npy", tpos)
        print(f"Saved test_scores.npy & test_pos.npy in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
