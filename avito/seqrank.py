"""Sequence ranker on raw embeddings: candidate->history attention + candidate-set transformer (CPU)."""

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

N_CAT, N_TYPE, N_SRC = 54, 11, 31
FLOATS = ["f1", "f2", "f3", "f4", "f5"]
STATS = ["st_ic", "st_ip", "st_ucc", "st_ucp"]  # log1p of item / user-category impressions and positives in past train
POPS = ["pp_u", "pp_t1", "pp_tx"]  # log1p of other users whose history holds the item: any event, type 1, type > 1
STAT_CUTOFFS = (1789074048, 1789506048, 1789851649)  # train statistics stages: 0, 5, 10 and 14 days of data


class Split:
    """Flat arrays of one split; item embeddings stay in the int8 memmap."""

    def __init__(self, root, data, name, mmap=False):
        d = Path(root) / name
        load = lambda n: np.load(d / f"{n}.npy", mmap_mode="r" if mmap else None)  # noqa: E731
        self.name = name
        self.feed_id, self.timestamp = load("feed_id"), load("timestamp")
        self.m, self.h = np.asarray(load("m")), np.asarray(load("h"))
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.ho = np.r_[0, np.cumsum(self.h, dtype=np.int64)]
        self.user = load("user_embedding")
        self.f = [load(n) for n in FLOATS]
        self.st = [load(n) for n in STATS] if (d / "st_ic.npy").exists() else None
        self.pp = [load(n) for n in POPS] if (d / "pp_u.npy").exists() else None
        self.pq = [load(n) for n in ("pq_u", "pq_t1", "pq_tx")] if (d / "pq_win.npy").exists() else None
        if self.pq is not None:
            self.qgap, self.qwin = np.asarray(load("pq_gap")), np.asarray(load("pq_win"))
        self.cat, self.eidx = load("category_id"), load("item_id__embedding_idx")
        self.target = load("target") if (d / "target.npy").exists() else None
        self.pos = load("pos") if (d / "pos.npy").exists() else None
        self.item_id = load("item_id") if (d / "item_id.npy").exists() else None
        self.teach = None  # teacher logits for distillation, set by the trainer
        self.dom = None  # per-feed probability of random display (domain input), set by the trainer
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
        if self.st is not None:
            cs = np.zeros((B, M, 4), np.float32)
            for k in range(4):
                cs[:, :, k][cmask] = self.st[k][r]
            stage = np.searchsorted(STAT_CUTOFFS, np.asarray(self.timestamp[feeds]), side="right")
            extra = dict(cs=torch.from_numpy(cs), sdays=torch.from_numpy(np.array([0.0, 5.0, 10.0, 14.0], np.float32)[stage]))
        if self.pp is not None:
            cp = np.zeros((B, M, 3), np.float32)
            for k in range(3):
                cp[:, :, k][cmask] = self.pp[k][r]
            extra["cp"] = torch.from_numpy(cp)
        if self.pq is not None:
            cq = np.zeros((B, M, 3), np.float32)
            for k in range(3):
                cq[:, :, k][cmask] = self.pq[k][r]
            extra["cq"] = torch.from_numpy(cq)
            extra["qgw"] = torch.from_numpy(np.stack([self.qgap[feeds] / 10.0, self.qwin[feeds] / 14.0], 1).astype(np.float32))
        if self.target is not None:
            y[cmask] = self.target[r]
        if self.pos is not None:
            cpos = np.full((B, M), 1e6, np.float32)
            cpos[cmask] = self.pos[r]
            extra["cpos"] = torch.from_numpy(cpos)
        if self.dom is not None:
            extra["dom"] = torch.from_numpy(np.asarray(self.dom[feeds], np.float32))
        if self.teach is not None:
            ct = np.zeros((B, M), np.float32)
            ct[cmask] = self.teach[r]
            extra["ct"] = torch.from_numpy(ct)
        hmask = np.arange(H)[None] < h[:, None]
        if hmask.any():
            r = (self.ho[feeds][:, None] + np.arange(H)[None])[hmask]
            idx = np.asarray(self.heidx[r])
            e = self.emb[np.maximum(idx, 0)]
            e[idx < 0] = 0
            he[hmask] = e
            hmiss[hmask] = idx < 0
            hcat[hmask] = self.hcat[r]
            htype[hmask] = self.htype[r]
            hsrc[hmask] = self.hsrc[r]
        ts = np.asarray(self.timestamp[feeds]).astype(np.int64)
        hour = ((ts % 86400) / 3600.0).astype(np.float32)
        t = torch.from_numpy
        return dict(
            ce=t(ce), he=t(he), cf=t(cf), ccat=t(ccat), cmiss=t(cmiss), y=t(y),
            hcat=t(hcat), htype=t(htype), hsrc=t(hsrc), hmiss=t(hmiss),
            user=t(np.ascontiguousarray(self.user[feeds])), m=t(m.astype(np.int64)), h=t(h.astype(np.int64)),
            hour=t(hour), **extra,
        )  # fmt: skip


def make_batches(m, feeds, budget, rng, shuffle=True, max_feeds=256):
    """Token-budget batches of similar candidate counts."""
    feeds = np.asarray(feeds)
    if shuffle:
        feeds = rng.permutation(feeds)
        chunk = 4096
        feeds = np.concatenate(
            [c[np.argsort(m[c], kind="stable")] for c in (feeds[i : i + chunk] for i in range(0, len(feeds), chunk))]
        )
    else:
        feeds = feeds[np.argsort(m[feeds], kind="stable")]
    out, cur, cur_max = [], [], 0
    for f in feeds:
        new_max = max(cur_max, int(m[f]))
        if cur and (new_max * (len(cur) + 1) > budget or len(cur) >= max_feeds):
            out.append(np.array(cur))
            cur, new_max = [], int(m[f])
        cur.append(f)
        cur_max = new_max
    if cur:
        out.append(np.array(cur))
    if shuffle:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


CAND_KEYS = ("ce", "cf", "ccat", "cmiss", "y", "cs", "cp", "cq", "cpos", "ct")


def subset_candidates(b, rng, p, lo):
    """Training augmentation: with probability p a feed keeps its positives and a random share (lo..1) of its negatives."""
    m, y = b["m"].numpy(), b["y"].numpy()
    B, M = y.shape
    valid = np.arange(M)[None] < m[:, None]
    share = rng.uniform(lo, 1.0, B)
    drop = (rng.random((B, M)) > share[:, None]) & (y < 0.5) & (rng.random(B) < p)[:, None]
    keep = valid & ~drop
    few = keep.sum(1) < 5
    keep[few] = valid[few]
    m2 = keep.sum(1)
    M2 = int(m2.max())
    idx = torch.from_numpy(np.argsort(~keep, axis=1, kind="stable")[:, :M2])  # kept candidates first, in their order
    pad = torch.from_numpy(np.arange(M2)[None] >= m2[:, None])
    for k in CAND_KEYS:
        if k in b:
            v = b[k]
            g = torch.gather(v, 1, idx.view(B, M2, *([1] * (v.dim() - 2))).expand(B, M2, *v.shape[2:]))
            g[pad] = 1e6 if k == "cpos" else 0
            b[k] = g
    b["m"] = torch.from_numpy(m2.astype(np.int64))
    return b


class BatchData(torch.utils.data.Dataset):
    def __init__(self, split, batches, max_hist, aug=None):
        self.split, self.batches, self.max_hist, self.aug = split, batches, max_hist, aug

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        out = self.split.batch(self.batches[i], self.max_hist)
        if self.aug:
            p, lo, seed = self.aug
            out = subset_candidates(out, np.random.default_rng([seed, i]), p, lo)
        out["feeds"] = torch.from_numpy(self.batches[i].astype(np.int64))
        return out


def loader(split, batches, max_hist, workers, aug=None):
    return torch.utils.data.DataLoader(
        BatchData(split, batches, max_hist, aug), batch_size=None, shuffle=False, num_workers=workers,
        prefetch_factor=4 if workers else None, persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )  # fmt: skip


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.0, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):
        y = self.n1(x)
        x = x + self.drop(self.attn(y, y, y, key_padding_mask=pad, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class BiasBlock(nn.Module):
    """Self-attention over candidates; embedding cosine and category match bias every head."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.sim_scale = nn.Parameter(torch.full((heads,), 1.0))
        self.cat_bias = nn.Parameter(torch.zeros(heads))
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad, sim, same):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        bias = self.sim_scale.view(1, -1, 1, 1) * sim[:, None] + self.cat_bias.view(1, -1, 1, 1) * same[:, None]
        bias = bias.masked_fill(pad[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.o(y.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.n2(x)))


class CrossAttention(nn.Module):
    """Candidates attend to history; cosine similarity and category match bias every head."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.sim_scale = nn.Parameter(torch.full((heads,), 5.0))
        self.cat_bias = nn.Parameter(torch.zeros(heads))
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, c, t, sim, same, hpad):
        B, M, d = c.shape
        H = t.shape[1]
        q = self.q(self.nq(c)).view(B, M, self.heads, self.dk).transpose(1, 2)
        tn = self.nk(t)
        k = self.k(tn).view(B, H, self.heads, self.dk).transpose(1, 2)
        v = self.v(tn).view(B, H, self.heads, self.dk).transpose(1, 2)
        a = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        a = a + self.sim_scale.view(1, -1, 1, 1) * sim[:, None] + self.cat_bias.view(1, -1, 1, 1) * same[:, None]
        a = a.masked_fill(hpad[:, None, None, :], -1e4).softmax(-1)
        out = (a @ v).transpose(1, 2).reshape(B, M, d)
        return self.o(out)


class SeqRanker(nn.Module):
    def __init__(self, d=96, heads=4, set_layers=2, hist_layers=0, dropout=0.1, max_hist=256, set_bias=False, rank_feats=False, stats=False, pop=False, inter_cross=False, mim=False, pos_aux=False, pos_in=False, pos_pair=False, pal=False, pos_last=False, domain=False, pos_abs=False):
        super().__init__()
        self.cfg = dict(d=d, heads=heads, set_layers=set_layers, hist_layers=hist_layers, dropout=dropout,
                        max_hist=max_hist, set_bias=set_bias, rank_feats=rank_feats, stats=stats, pop=pop, inter_cross=inter_cross, mim=mim, pos_aux=pos_aux, pos_in=pos_in, pos_pair=pos_pair, pal=pal, pos_last=pos_last, domain=domain, pos_abs=pos_abs)  # fmt: skip
        # domain input: p(random display) per feed (val/test = 1) times learned vectors, zero-initialised so a
        # checkpoint without it starts unchanged
        self.domain = domain
        if domain:
            self.dom_c, self.dom_u = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        # privileged teacher: the shown position (train only) enters as an input
        self.pos_mlp = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d)) if pos_in else None
        self.set_bias, self.rank_feats, self.stats, self.pop = set_bias, rank_feats, stats, int(pop)
        self.item = nn.Linear(128, d)
        self.user = nn.Linear(128, d)
        self.ccat, self.hcat = nn.Embedding(N_CAT, d), nn.Embedding(N_CAT, d)
        self.htype, self.hsrc = nn.Embedding(N_TYPE, d), nn.Embedding(N_SRC, d)
        self.hpos = nn.Embedding(max_hist, d)
        self.hmiss = nn.Parameter(torch.zeros(d))
        self.fbins = nn.ModuleList([nn.Embedding(34, d) for _ in range(5)])
        n_scalar = 5 + 1 + 2 + 3 + (N_TYPE + 9) + 3 + (9 if set_bias else 0) + (14 if rank_feats else 0) + (11 if stats else 0) + (8 if pop else 0) + (2 if pop == 2 else 0)
        self.scalar = nn.Sequential(nn.Linear(n_scalar, d), nn.GELU(), nn.Linear(d, d))
        self.type_w = nn.Embedding(N_TYPE, 4)
        self.hist_blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(hist_layers)])
        self.cross = CrossAttention(d, heads, dropout)
        self.cross2 = CrossAttention(d, heads, dropout)
        self.mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.set_blocks = nn.ModuleList([(BiasBlock if set_bias else Block)(d, heads, dropout) for _ in range(set_layers)])
        self.mim, self.aux_loss = mim, None
        self.pos_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 + int(pos_pair) + int(pos_last) + 3 * int(pos_abs))) if pos_aux else None
        self.pos_out = None
        if mim:  # masked history item modelling: recover the hidden item's embedding among the batch's other hidden items
            self.mask_tok = nn.Parameter(torch.zeros(d))
            self.mim_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 128))
        self.inter = nn.ModuleList([CrossAttention(d, heads, dropout) for _ in range(set_layers if inter_cross else 0)])
        self.inter_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(set_layers if inter_cross else 0)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # position-bias aware learning: an additive logit of the shown position, used in training only
        self.pal = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, 1)) if pal else None
        if pal:
            nn.init.zeros_(self.pal[2].weight)
            nn.init.zeros_(self.pal[2].bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, b):
        ce = F.normalize(b["ce"].float(), dim=-1)
        he = F.normalize(b["he"].float(), dim=-1)
        u = F.normalize(b["user"].float(), dim=-1)
        B, M, _ = ce.shape
        H = he.shape[1]
        dev = ce.device
        cpad = torch.arange(M, device=dev)[None] >= b["m"][:, None]
        hpad = torch.arange(H, device=dev)[None] >= b["h"][:, None]
        hvalid = (~hpad).float()
        no_hist = (b["h"] == 0)[:, None]
        hpad_attn = hpad & ~no_hist  # an empty history attends to padding instead of producing NaN

        sim = ce @ he.transpose(1, 2)  # [B,M,H]
        same = ((b["ccat"][:, :, None] == b["hcat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float()
        same = same * hvalid[:, None]
        neg = (1 - hvalid)[:, None] * 2.0
        simm = sim - neg - b["hmiss"][:, None] * 2.0  # padded/missing events never win a max
        feats = [b["cf"], b["cmiss"][..., None], (ce @ u[:, :, None]), (b["ce"].float().norm(dim=-1, keepdim=True) / 400.0)]
        hcount = b["h"].clamp(min=1).float()[:, None, None]
        feats += [
            simm.amax(-1, keepdim=True).clamp(min=-1),
            simm[:, :, : min(8, H)].amax(-1, keepdim=True).clamp(min=-1),
            simm[:, :, : min(32, H)].amax(-1, keepdim=True).clamp(min=-1),
        ]
        type_hot = F.one_hot(b["htype"], N_TYPE).float() * hvalid[..., None]  # [B,H,T]
        per_type = (simm[:, :, None, :] - (1 - type_hot.transpose(1, 2))[:, None] * 2.0).amax(-1).clamp(min=-1)  # [B,M,T]
        k_top = min(5, H)
        top = simm.topk(k_top, dim=-1).values.clamp(min=-1)
        top = F.pad(top, (0, 5 - k_top), value=-1.0)
        same_sim = (simm - (1 - same) * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        same_cnt = same.sum(-1, keepdim=True)
        feats += [per_type, top, same_sim, torch.log1p(same_cnt) / 5.0, same_cnt / hcount,
                  (sim * hvalid[:, None]).sum(-1, keepdim=True) / hcount]  # fmt: skip
        ones = torch.ones(B, M, 1, device=dev)
        feats += [ones * (b["m"].float().log()[:, None, None] / 5.0), ones * (torch.log1p(b["h"].float())[:, None, None] / 5.0),
                  ones * (b["hour"][:, None, None] / 24.0)]  # fmt: skip
        if self.stats:  # counts are turned into per-5-day rates so that 14-day val/test statistics match train
            days = b["sdays"].clamp(min=1.0)[:, None, None] / 5.0
            cnt_s = torch.expm1(b["cs"])
            ic, ip, uc, up = cnt_s.unbind(-1)
            feats += [torch.log1p(cnt_s / days) / 5.0, ((ip + 0.1) / (ic + 5.0))[..., None] * 10, ((ip + 1.0) / (ic + 50.0))[..., None] * 10,
                      ((up + 0.1) / (uc + 5.0))[..., None] * 10, ((up + 1.0) / (uc + 50.0))[..., None] * 10,
                      (ic > 0).float()[..., None], (uc > 0).float()[..., None], ones * (b["sdays"][:, None, None] / 14.0)]  # fmt: skip
        if self.pop:
            cp = b["cq"] if self.pop == 2 else b["cp"]
            pu, p1, px = torch.expm1(cp).unbind(-1)
            valid_c = (~cpad).float()
            below = ((pu[:, None, :] < pu[:, :, None]).float() * valid_c[:, None]).sum(-1) / (b["m"].float() - 1).clamp(min=1)[:, None]
            if self.pop == 2:
                feats += [b["qgw"][:, None, :].expand(-1, cp.shape[1], -1)]
            feats += [cp / 5.0, (p1 / (pu + 5.0))[..., None], (px / (pu + 5.0))[..., None], (pu > 0).float()[..., None],
                      (pu / (pu.sum(-1, keepdim=True) + 1.0))[..., None] * 10, below[..., None]]  # fmt: skip
        if self.set_bias or self.rank_feats:
            cvalid = (~cpad).float()
            eye = torch.eye(M, device=dev)[None]
            others = (b["m"].float() - 1).clamp(min=1)[:, None, None]
            csame = ((b["ccat"][:, :, None] == b["ccat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float()
            csame = csame * cvalid[:, None] * (1 - eye)
        if self.rank_feats:  # within-feed and within-category percentiles of the strongest scalar signals
            vals = torch.cat([b["cf"], feats[2], feats[4]], -1)  # f1..f5, user cosine, max history cosine
            lower = (vals[:, None, :, :] < vals[:, :, None, :]).float()  # [B,i,j,K]: candidate j is below candidate i
            feats += [(lower * cvalid[:, None, :, None]).sum(2) / others,
                      (lower * csame[..., None]).sum(2) / csame.sum(-1, keepdim=True).clamp(min=1)]  # fmt: skip
        if self.set_bias:
            cc = (ce @ ce.transpose(1, 2)) * cvalid[:, None] * cvalid[:, :, None] * (1 - eye)  # [B,M,M], no self, no padding
            ccm = cc - (1 - cvalid[:, None] * (1 - eye)) * 2.0 - b["cmiss"][:, None] * 2.0
            k3 = min(3, M)
            top3 = F.pad(ccm.topk(k3, dim=-1).values.clamp(min=-1), (0, 3 - k3), value=-1.0)
            cnt = (ccm[..., None] > ccm.new_tensor([0.5, 0.7, 0.9])).float().sum(-2)
            feats += [top3, torch.log1p(cnt) / 5.0, cnt[..., :1] / others, cc.sum(-1, keepdim=True) / others,
                      csame.sum(-1, keepdim=True) / others]  # fmt: skip
        scalars = torch.cat(feats, -1)

        c = self.item(ce) + self.ccat(b["ccat"]) + self.scalar(scalars)
        bins = (b["cf"] * 32).round().long().clamp(0, 33)
        for k in range(5):
            c = c + self.fbins[k](bins[..., k])
        if self.pos_mlp is not None and "cpos" in b:
            prank = b["cpos"].argsort(-1).argsort(-1).float()
            mm1 = (b["m"].float() - 1).clamp(min=1)[:, None]
            praw = b["cpos"].clamp(max=1000.0)
            pf = torch.stack([prank / mm1, torch.log1p(prank) / 5.0, torch.log1p(praw) / 5.0, (mm1 - prank).clamp(min=0).add(1).log() / 5.0], -1)
            c = c + self.pos_mlp(pf.to(c.dtype))
        t_item = self.item(he) + self.hcat(b["hcat"])
        masked = None
        if self.mim and self.training:
            masked = (torch.rand(B, H, device=dev) < 0.15) & ~hpad & (b["hmiss"] < 0.5)
            t_item = torch.where(masked[..., None], self.mask_tok.to(t_item.dtype), t_item)
        t = (
            t_item + self.htype(b["htype"]) + self.hsrc(b["hsrc"])
            + self.hpos(torch.arange(H, device=dev))[None] + b["hmiss"][..., None] * self.hmiss
        )  # fmt: skip
        for blk in self.hist_blocks:
            t = blk(t, hpad_attn)
        self.aux_loss = None
        if masked is not None and masked.sum() > 1:
            idx = masked.nonzero()
            if len(idx) > 2048:
                idx = idx[torch.randperm(len(idx), device=dev)[:2048]]
            tgt = he[idx[:, 0], idx[:, 1]].float()
            with torch.autocast(device_type=dev.type, enabled=False):
                pred = F.normalize(self.mim_head(t[idx[:, 0], idx[:, 1]].float()), dim=-1)
                lg = pred @ tgt.T / 0.07
                dup = (tgt @ tgt.T > 0.999) & ~torch.eye(len(idx), dtype=torch.bool, device=dev)  # same item elsewhere: not a negative
                self.aux_loss = F.cross_entropy(lg.masked_fill(dup, -1e4), torch.arange(len(idx), device=dev))
        has_hist = (~no_hist).float()[:, :, None]
        c = c + self.drop(self.cross(c, t, sim, same, hpad_attn)) * has_hist
        c = c + self.drop(self.cross2(c, t, sim, same, hpad_attn)) * has_hist
        c = c + self.mix(c)
        uu = self.user(u)
        if self.domain:
            dom = b["dom"].to(c.dtype) if "dom" in b else torch.ones(B, device=dev, dtype=c.dtype)
            c = c + dom[:, None, None] * self.dom_c
            uu = uu + dom[:, None] * self.dom_u
        x = torch.cat([uu[:, None], c], 1)
        pad = F.pad(cpad, (1, 0), value=False)
        if self.set_bias:
            sim_set, same_set = F.pad(cc, (1, 0, 1, 0)), F.pad(csame, (1, 0, 1, 0))
        for li, blk in enumerate(self.set_blocks):
            x = blk(x, pad, sim_set, same_set) if self.set_bias else blk(x, pad)
            if len(self.inter):
                upd = self.drop(self.inter[li](self.inter_norm[li](x[:, 1:]), t, sim, same, hpad_attn)) * has_hist
                x = torch.cat([x[:, :1], x[:, 1:] + upd], 1)
        out = x[:, 1:].float()
        if self.pos_head is not None:
            with torch.autocast(device_type=out.device.type, enabled=False):
                self.pos_out = self.pos_head(out)
        with torch.autocast(device_type=out.device.type, enabled=False):  # bf16 logits collapse into ties
            logits = self.head(out).squeeze(-1)
            if self.pal is not None and self.training and "cpos" in b:
                prank = b["cpos"].argsort(-1).argsort(-1).float()
                mm1 = (b["m"].float() - 1).clamp(min=1)[:, None]
                praw = b["cpos"].clamp(max=1000.0)
                pf = torch.stack([(prank / mm1).clamp(max=1.0), torch.log1p(prank) / 5.0, torch.log1p(praw) / 5.0,
                                  (mm1 - prank).clamp(min=0).add(1).log() / 5.0, (mm1 + 1).log().expand_as(prank) / 5.0], -1)  # fmt: skip
                logits = logits + self.pal(pf).squeeze(-1)
            return logits, cpad


def pair_terms(logits, y, cpad):
    """diff[b,i,j] = s_i - s_j and the mask of (positive i, valid negative j) pairs."""
    valid = (~cpad).float()
    diff = logits[:, :, None] - logits[:, None, :]
    return diff, (y * valid)[:, :, None] * ((1 - y) * valid)[:, None, :], valid


def lambda_loss(logits, y, cpad):
    """Pairwise logistic loss weighted by |delta NDCG| of swapping the pair at the current ranks (LambdaRank)."""
    diff, pm, valid = pair_terms(logits, y, cpad)
    with torch.no_grad():
        rank = 1.0 + ((diff < 0).float() * valid[:, None, :]).sum(-1)  # 1 + number of candidates scored higher
        disc = 1.0 / torch.log2(1.0 + rank)
        npos = (y * valid).sum(-1)
        k = torch.arange(1, logits.shape[1] + 1, device=logits.device).float()
        ideal = torch.cumsum(1.0 / torch.log2(1.0 + k), 0)
        idcg = ideal[(npos.long() - 1).clamp(min=0)]
        w = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None] * pm
    return (w * F.softplus(-diff)).sum() / (npos > 0).float().sum().clamp(min=1)


def triplet_loss(logits, y, cpad, margin, k=5):
    """Hinge on each positive against its k hardest negatives of the same feed."""
    valid = ~cpad
    neg = logits.masked_fill(~valid | (y > 0), -1e4)
    hard = neg.topk(min(k, logits.shape[1]), dim=-1).values  # [B,k]
    ok = (hard > -1e3).float()[:, None, :] * (y * valid.float())[:, :, None]
    loss = F.relu(margin - (logits[:, :, None] - hard[:, None, :])) * ok
    return loss.sum() / ok.sum().clamp(min=1)


def pos_pair_loss(out, cpos, cpad, fw=None):
    """Pairwise logistic loss on the shown order: the 4th output of the position head should rank earlier-shown items higher."""
    s = out[..., 3]
    valid = (~cpad).float()
    if fw is not None:  # per-feed weight (0 = shown order carries no information)
        valid = valid * fw[:, None]
    before = (cpos[:, :, None] < cpos[:, None, :]).float() * valid[:, :, None] * (~cpad).float()[:, None, :]
    return (F.softplus(-(s[:, :, None] - s[:, None, :])) * before).sum() / before.sum().clamp(min=1)


def masked_mean(x, valid, fw=None):
    """Mean of x over valid entries without boolean indexing (which would force a host sync); fw: optional per-feed weights."""
    if fw is None:
        return torch.where(valid, x, torch.zeros_like(x)).sum() / valid.sum().clamp(min=1)
    w = valid.to(x.dtype) * fw[:, None].to(x.dtype)
    return (x * w).sum() / w.sum().clamp(min=1e-6)


def pos_last_loss(s, cpos, cpad, m, fw=None):
    """BCE on 'this candidate was the last one shown' (train only): the feed log usually ends at the item the user opened."""
    rank = cpos.argsort(-1).argsort(-1)
    tgt = (rank == (m[:, None] - 1)).float()
    return masked_mean(F.binary_cross_entropy_with_logits(s, tgt, reduction="none"), ~cpad, fw)


def pos_loss(out, cpos, cpad, m, fw=None):
    """Shown-position targets (train only): relative rank in the feed, among the last 3 shown, among the first 3."""
    valid = ~cpad
    rank = cpos.argsort(-1).argsort(-1).float()  # padding carries 1e6 and sorts last
    mm = m.float()[:, None]
    rel = (rank / (mm - 1).clamp(min=1)).clamp(max=1.0)
    tgt = torch.stack([rel, (rank >= mm - 3).float(), (rank < 3).float()], -1)
    loss = masked_mean(F.binary_cross_entropy_with_logits(out[..., :3], tgt, reduction="none").mean(-1), valid, fw)
    with torch.no_grad():
        mae = masked_mean((out[..., 0].sigmoid() - rel).abs(), valid)
        hit = (rank.gather(1, out[..., 1].masked_fill(cpad, -1e4).argmax(-1, keepdim=True)) >= mm - 3).float().mean()
    return loss, mae, hit  # tensors: no host sync per step


def pos_abs_loss(out, cpos, cpad, fw=None):
    """Absolute production rank in the candidate pool (train only): among the first 10 / 30 / 100 of up to 300."""
    tgt = torch.stack([(cpos < 10).float(), (cpos < 30).float(), (cpos < 100).float()], -1)
    return masked_mean(F.binary_cross_entropy_with_logits(out, tgt, reduction="none").mean(-1), ~cpad, fw)


def exam_weights(cpos, y, cpad, w0, slack=2):
    """BCE weights: negatives shown more than `slack` places after the feed's last click were probably not examined."""
    rank = cpos.argsort(-1).argsort(-1).float()
    last = (rank * y).max(-1, keepdim=True).values
    return torch.where((rank > last + slack) & (y < 0.5), w0, 1.0).masked_fill(cpad, 0.0)


def loss_fn(logits, y, cpad, bce_w, list_w, lam_w=0.0, trip_w=0.0, margin=1.0, w=None, feed_bal=0.0, soft=False):
    valid = ~cpad
    out = 0.0
    if lam_w:
        out = out + lam_w * lambda_loss(logits, y, cpad)
    if trip_w:
        out = out + trip_w * triplet_loss(logits, y, cpad, margin)
    if bce_w and w is not None:
        out = out + bce_w * (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum()
    elif bce_w:
        yb = y
        if soft:  # NDCG-optimal pointwise target: y / IDCG(number of clicks in the feed)
            k = torch.arange(1, logits.shape[1] + 1, device=logits.device).float()
            ideal = torch.cumsum(1.0 / torch.log2(1.0 + k), 0)
            yb = y / ideal[(y.sum(-1).long() - 1).clamp(min=0)][:, None]
        per = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
        bce = masked_mean(per, valid)
        if feed_bal:  # the metric weighs feeds equally: mix in the mean over feeds of the per-feed mean
            by_feed = torch.where(valid, per, torch.zeros_like(per)).sum(-1) / valid.sum(-1).clamp(min=1)
            bce = (1 - feed_bal) * bce + feed_bal * by_feed.mean()
        out = out + bce_w * bce
    if list_w:
        logp = logits.masked_fill(cpad, -1e4).log_softmax(-1)
        npos = y.sum(-1).clamp(min=1)
        out = out + list_w * (-(logp * y).sum(-1) / npos).mean()
    return out


def to_device(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()} if dev.type != "cpu" else b


def run_model(model, b, with_pad=False):
    if next(model.parameters()).device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, cpad = model(b)
        logits = logits.float()
    else:
        logits, cpad = model(b)
    return (logits, cpad) if with_pad else logits


@torch.inference_mode()
def predict(model, split, feeds, budget, workers, max_hist):
    model.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    dev = next(model.parameters()).device
    for b in loader(split, batches, max_hist, workers):
        feeds_b = b.pop("feeds").numpy()
        logits = run_model(model, to_device(b, dev)).float().cpu().numpy()
        for row, feed in enumerate(feeds_b):
            scores[split.co[feed] : split.co[feed + 1]] = logits[row, : split.m[feed]]
    return scores


def evaluate(split, scores, feeds):
    rows = np.concatenate([np.arange(split.co[f], split.co[f + 1]) for f in feeds])
    return float(ndcg_by_group(split.target[rows], scores[rows], split.m[feeds], cutoffs=(None,))["ndcg"].mean())


def feed_hash_fold(feed_ids, folds, seed=0):
    x = (np.asarray(feed_ids).astype(np.uint64) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(29)
    return (x % np.uint64(folds)).astype(np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="artifacts/nn")
    p.add_argument("--data", default="data/competition")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-split", default="train")
    p.add_argument("--train-feeds", type=int, default=0, help="0 = all")
    p.add_argument("--train-from", type=int, default=0, help="unix time: keep train feeds at or after it (0 = no limit)")
    p.add_argument("--train-to", type=int, default=0, help="unix time: keep train feeds before it (0 = no limit)")
    p.add_argument("--fold", type=int, default=-1, help="train on val folds != fold, evaluate on fold")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--init", type=Path)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--d", type=int, default=96)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--set-layers", type=int, default=2)
    p.add_argument("--hist-layers", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-hist", type=int, default=256)
    p.add_argument("--bce", type=float, default=1.0)
    p.add_argument("--listwise", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--set-bias", type=int, default=0, help="candidate-candidate similarity bias and set features")
    p.add_argument("--rank-feats", type=int, default=0, help="within-feed percentile features")
    p.add_argument("--stats", type=int, default=0, help="item and user-category statistics from past train")
    p.add_argument("--pop", type=int, default=0, help="item popularity in other users' histories")
    p.add_argument("--lambda-w", type=float, default=0.0, help="weight of the delta-NDCG pairwise loss")
    p.add_argument("--triplet", type=float, default=0.0, help="weight of the hard-negative triplet loss")
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--pos-aux", type=float, default=0.0, help="weight of the shown-position auxiliary loss (train has pos)")
    p.add_argument("--exam-w", type=float, default=1.0, help="BCE weight of negatives shown after the last click (unexamined)")
    p.add_argument("--pos-pair", type=float, default=0.0, help="weight of the pairwise shown-order loss (needs --pos-aux > 0)")
    p.add_argument("--pos-in", type=int, default=0, help="teacher mode: shown position as an input (val NDCG is then meaningless)")
    p.add_argument("--distill", type=float, default=0.0, help="weight of BCE against teacher probabilities")
    p.add_argument("--teacher", type=Path, help="npy of teacher logits for every train candidate")
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--mim", type=float, default=0.0, help="weight of the masked history item contrastive loss")
    p.add_argument("--inter-cross", type=int, default=0, help="decoder style: history cross-attention after every set block")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights used for evaluation and checkpoints")
    p.add_argument("--ram", action="store_true", help="load train arrays into RAM instead of mmap")
    p.add_argument("--pos-last", type=float, default=0.0, help="weight of the 'last shown item' BCE target (needs --pos-aux > 0)")
    p.add_argument("--pseudo", type=Path, help="npy of teacher logits for every test candidate: pseudo-labelled test batches")
    p.add_argument("--pseudo-every", type=int, default=8, help="add one pseudo-labelled test batch every N steps")
    p.add_argument("--pseudo-w", type=float, default=1.0)
    p.add_argument("--pseudo-half", type=int, default=-1, help="0/1: use only that half of test feeds (the other half stays unseen)")
    p.add_argument("--compile", type=int, default=0, help="torch.compile the training forward (dynamic shapes)")
    p.add_argument("--pal", type=int, default=0, help="additive shown-position logit in training (PAL), dropped at inference")
    p.add_argument("--start-step", type=int, default=0, help="resume the LR schedule of an --init checkpoint at this step")
    p.add_argument("--exclude-feeds", nargs="*", default=[],
                   help="train feed indices to leave out, as file.npy or file.npz:key (e.g. random-display holdout / cross-fitting half)")
    p.add_argument("--domain", default="", help="npy: per-train-feed probability of random display; adds a domain input (val/test = 1)")
    p.add_argument("--domain-pos-mask", type=int, default=1, help="with --domain: weight position losses by 1 - p(random)")
    p.add_argument("--cand-drop", type=float, default=0.0, help="probability that a train feed is shown as a random subset of its candidates")
    p.add_argument("--cand-lo", type=float, default=0.4, help="with --cand-drop: lowest share of negatives kept")
    p.add_argument("--pos-abs", type=float, default=0.0, help="weight of the absolute pool-rank targets (needs --pos-aux > 0)")
    p.add_argument("--feed-bal", type=float, default=0.0, help="share of the BCE averaged per feed instead of per candidate")
    p.add_argument("--soft-target", type=int, default=0, help="BCE target y / IDCG(K) instead of y")
    p.add_argument("--holdout-feeds", default="",
                   help="train feeds (file.npy or file.npz:key) scored at every checkpoint as a second validation set; excluded from training")
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    val = Split(a.root, a.data, "val")
    val_feeds = np.arange(len(val))
    hold = None
    if a.train_split == "val":
        train = val
        fold = feed_hash_fold(val.feed_id, a.folds)
        train_feeds = val_feeds[fold != a.fold] if a.fold >= 0 else val_feeds
        val_feeds = val_feeds[fold == a.fold] if a.fold >= 0 else val_feeds
    else:
        train = Split(a.root, a.data, "train", mmap=not a.ram)
        train_feeds = np.arange(len(train))
        if a.distill:
            train.teach = np.load(a.teacher, mmap_mode=None if a.ram else "r")
            assert len(train.teach) == train.co[-1]
        tsr = np.asarray(train.timestamp)
        keep = (tsr >= a.train_from) & ((tsr < a.train_to) if a.train_to else True)
        train_feeds = train_feeds[keep]
        for spec in a.exclude_feeds:
            path, _, key = spec.partition(":")
            drop = np.load(path)[key] if key else np.load(path)
            train_feeds = train_feeds[~np.isin(train_feeds, drop)]
            print(f"excluded {len(drop)} feeds from {spec}", flush=True)
        if a.holdout_feeds:
            path, _, key = a.holdout_feeds.partition(":")
            hold = np.sort(np.load(path)[key] if key else np.load(path))
            train_feeds = train_feeds[~np.isin(train_feeds, hold)]
            print(f"holdout {len(hold)} train feeds", flush=True)
        if a.train_feeds:
            train_feeds = np.sort(rng.choice(train_feeds, min(a.train_feeds, len(train_feeds)), replace=False))

    if a.domain:
        train.dom = np.load(a.domain).astype(np.float32)
        assert len(train.dom) == len(train), "domain file must hold one value per train feed"
    if a.init:
        ck = torch.load(a.init, weights_only=True)
        model = SeqRanker(**{**ck["cfg"], **({"domain": True} if a.domain else {})})
        model.load_state_dict(ck["state"], strict=not a.domain)
    else:
        model = SeqRanker(a.d, a.heads, a.set_layers, a.hist_layers, a.dropout, 256, bool(a.set_bias), bool(a.rank_feats), bool(a.stats), int(a.pop), bool(a.inter_cross), a.mim > 0, a.pos_aux > 0, bool(a.pos_in), a.pos_pair > 0, bool(a.pal), a.pos_last > 0, bool(a.domain), a.pos_abs > 0)
    dev = torch.device(a.device)
    model.to(dev)
    print("parameters", sum(x.numel() for x in model.parameters()), flush=True)
    decay = [x for n, x in model.named_parameters() if x.ndim > 1]
    rest = [x for n, x in model.named_parameters() if x.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr,
                            fused=dev.type == "cuda")  # fmt: skip
    fwd = torch.compile(model, dynamic=True) if a.compile else model

    per_epoch = len(make_batches(train.m, train_feeds, a.budget, rng))
    total = int(per_epoch * a.epochs)
    warm = min(1000, total // 20) if not a.start_step else 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s + a.start_step, total) / total))
    )
    print(f"train feeds {len(train_feeds)}, batches/epoch {per_epoch}, steps {total}", flush=True)
    step, best, started, log = a.start_step, -1.0, time.time(), []
    pos_stat = [0.25, 0.0]
    running, seen = 0.0, 0  # running stays a device tensor between prints (no per-step sync)

    ema = [x.detach().clone() for x in model.parameters()] if a.ema else None

    def swap():
        if ema is not None:
            for x, e in zip(model.parameters(), ema):
                tmp = x.data.clone()
                x.data.copy_(e)
                e.copy_(tmp)

    def checkpoint(tag):
        nonlocal best
        swap()
        scores = predict(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist)
        ndcg = evaluate(val, scores, val_feeds)
        log.append(dict(step=step, ndcg=ndcg, minutes=(time.time() - started) / 60, loss=float(running) / max(seen, 1)))
        if hold is not None:
            hscores = predict(model, train, hold, a.budget * 2, a.workers, a.max_hist)
            log[-1]["holdout"] = evaluate(train, hscores, hold)
            hrows = np.concatenate([np.arange(train.co[f], train.co[f + 1]) for f in hold])
        print(json.dumps(log[-1]), flush=True)
        state = {"cfg": model.cfg, "state": model.state_dict(), "step": step, "ndcg": ndcg}
        torch.save(state, a.output / "last.pt")
        if ndcg > best:
            best = ndcg
            torch.save(state, a.output / "best.pt")
            np.save(a.output / "val_scores.npy", scores)
            if hold is not None:
                np.save(a.output / "holdout_scores.npy", hscores[hrows])
        (a.output / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}))
        swap()
        model.train()

    pseudo_iter = None
    if a.pseudo:  # target-domain inputs (shuffled test feeds) with the ensemble's soft labels
        ptest = Split(a.root, a.data, "test")
        ptest.teach = np.load(a.pseudo).astype(np.float32)
        assert len(ptest.teach) == ptest.co[-1]
        pfeeds = np.arange(len(ptest))
        if a.pseudo_half >= 0:
            pfeeds = pfeeds[feed_hash_fold(ptest.feed_id, 2, seed=7) == a.pseudo_half]
        print("pseudo-labelled test feeds", len(pfeeds), flush=True)

        def pseudo_batches():
            prng = np.random.default_rng(a.seed + 1)
            while True:
                for pb in loader(ptest, make_batches(ptest.m, pfeeds, a.budget, prng), a.max_hist, 2):
                    pb.pop("feeds")
                    yield pb

        pseudo_iter = pseudo_batches()

    if a.init:
        checkpoint("init")
    model.train()
    epoch = 0
    while step < total:
        batches = make_batches(train.m, train_feeds, a.budget, rng)
        epoch += 1
        aug = (a.cand_drop, a.cand_lo, a.seed * 1000 + epoch) if a.cand_drop > 0 else None
        for b in loader(train, batches, a.max_hist, a.workers, aug):
            b.pop("feeds")
            b = to_device(b, dev)
            logits, cpad = run_model(fwd, b, with_pad=True)
            ew = exam_weights(b["cpos"], b["y"], cpad, a.exam_w) if a.exam_w < 1 and "cpos" in b else None
            loss = loss_fn(logits, b["y"], cpad, a.bce, a.listwise, a.lambda_w, a.triplet, a.margin, ew, a.feed_bal, bool(a.soft_target))
            if a.distill:
                soft = torch.sigmoid(b["ct"] / a.temp)
                loss = loss + a.distill * F.binary_cross_entropy_with_logits(logits[~cpad], soft[~cpad])
            if a.mim and model.aux_loss is not None:
                loss = loss + a.mim * model.aux_loss
            if a.pos_aux and "cpos" in b:
                fw = (1.0 - b["dom"]) if a.domain and a.domain_pos_mask and "dom" in b else None
                pl_, mae_, hit_ = pos_loss(model.pos_out, b["cpos"], cpad, b["m"], fw)
                loss = loss + a.pos_aux * pl_
                if a.pos_pair:
                    loss = loss + a.pos_pair * pos_pair_loss(model.pos_out, b["cpos"], cpad, fw)
                if a.pos_last:
                    loss = loss + a.pos_last * pos_last_loss(model.pos_out[..., 3 + int(a.pos_pair > 0)], b["cpos"], cpad, b["m"], fw)
                if a.pos_abs:
                    loss = loss + a.pos_abs * pos_abs_loss(model.pos_out[..., -3:], b["cpos"], cpad, fw)
                pos_stat = [0.99 * pos_stat[0] + 0.01 * mae_, 0.99 * pos_stat[1] + 0.01 * hit_]
                if step % 1000 == 0:
                    print(f"pos-aux rel MAE {float(pos_stat[0]):.4f} (0.25 = no skill) last3 hit {float(pos_stat[1]):.4f}", flush=True)
            if pseudo_iter is not None and step % a.pseudo_every == 0:
                pb = to_device(next(pseudo_iter), dev)
                plog, ppad = run_model(fwd, pb, with_pad=True)
                soft = torch.sigmoid(pb["ct"] / a.temp)
                ploss = masked_mean(F.binary_cross_entropy_with_logits(plog, soft, reduction="none"), ~ppad)
                if a.listwise:
                    tp = (pb["ct"] / a.temp).masked_fill(ppad, -1e4).softmax(-1)
                    ploss = ploss + a.listwise * (-(tp * plog.masked_fill(ppad, -1e4).log_softmax(-1)).sum(-1)).mean()
                loss = loss + a.pseudo_w * ploss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                decay = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [x.data for x in model.parameters()], 1 - decay)
            running = running + loss.detach()
            seen += 1
            if step % 100 == 0:
                print(f"step {step}/{total} loss {float(running) / seen:.5f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - started) / (step - a.start_step):.3f}s/step", flush=True)
            if step % a.eval_every == 0 or step == total:
                checkpoint("step")
                running, seen = 0.0, 0
            if step >= total:
                break

    if a.predict_test:
        ck = torch.load(a.output / "best.pt", weights_only=True)
        model.load_state_dict(ck["state"])
        test = Split(a.root, a.data, "test")
        np.save(a.output / "test_scores.npy", predict(model, test, np.arange(len(test)), a.budget * 2, a.workers, a.max_hist))


if __name__ == "__main__":
    main()
