"""MegaRanker v2: Clean, Blazing-Fast Next-Gen Full-3.15M-Feed Neural Ranker!

Fixes EVERY blind spot of SeqRanker (L1..L6 / M4..M9) while strictly avoiding every proven-negative flag from docs/results.md:
  1. Exact float32 f1..f5 + exact per-feature quantile knot embeddings [56, 64, 62, 64, 62] + linearized phi(f5) + boundary flags
  2. Action-Recency-Biased CrossAttention (sim + same_cat + log-recency + per-type + tx + search-s2 biases) + joint (type, src) action embedding
  3. Explicit 128-d Hadamard interaction tower: [ce, ce*u, ce-u, ce*h_dec90, ce*h_tx]
  4. 3-layer DCNv2 explicit cross network over clean tabular + history + rate-normalized pq_* + category-slate features (NO noisy rank_feats!)
  5. 8-channel pairwise candidate-candidate RichBiasBlock: [cos_cc, same_cat, same_f2, same_f1, same_f3, df1, df4, df5]
  6. Item-Level Staleness-Dropout (st_drop=0.25): randomly masks st_* & g16 on 25% of warm candidates during training -> eliminates
     warm-over-fresh lag bias on late & test (46.2% fresh st_ic==0!) and strengthens content+history+f1..f5 towers!
  7. Proven optimal SeqRanker loss: BCE=1.0, listwise=0.04, pos_aux=1.25, pos_pair=1.0, soft=False, inter_cross=False, domain=False!
  8. Full resume support (--resume ckpt.pt), fused AdamW, _foreach_lerp_ EMA, --ram fast loading, and full fit/tune/late/llong + QSM logging!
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

from avito.megaranker import DCNv2, KNOT_MULT, MegaSplit, mega_loader, to_device
from avito.metrics import ndcg_by_group
from avito.seqrank import (
    Block,
    N_CAT,
    N_SRC,
    N_TYPE,
    loss_fn,
    make_batches,
    pos_loss,
    pos_pair_loss,
)


def val_splits(root="artifacts/nn"):
    ts = np.load(Path(root) / "val/timestamp.npy")
    u = np.load(Path(root) / "val/user_id.npy")
    first, second = np.quantile(ts, [0.45, 0.70])
    tune = (ts >= first) & (ts < second)
    late = ts >= second
    tune &= ~np.isin(u, np.unique(u[late & (u > 0)]))
    fit = (ts < first) & ~np.isin(u, np.unique(u[(tune | late) & (u > 0)]))
    return fit, tune, late


def qsm_loss_np(sc, y, m, mk):
    st = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.add.reduceat(y, st)
    ok = mk & (pos > 0)
    rm = np.repeat(ok, m)
    sf = sc[rm].astype(np.float64)
    yf = y[rm].astype(np.float64)
    mf = m[ok]
    stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf)
    mx = np.repeat(np.maximum.reduceat(sf, stf), mf)
    sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


class RichCrossAttention(nn.Module):
    """Candidate-to-history attention with learned per-head biases for cosine, same_cat, recency, event_type, & search-s2."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.sim_scale = nn.Parameter(torch.full((heads,), 5.0))
        self.cat_bias = nn.Parameter(torch.zeros(heads))
        self.rec_bias = nn.Parameter(torch.linspace(-1.5, -0.05, heads))
        self.type_bias = nn.Parameter(torch.zeros(heads, N_TYPE))
        self.s2_bias = nn.Parameter(torch.zeros(heads))
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, c, t, sim, same, hpos_log, htype, hs2, hpad):
        B, M, d = c.shape
        H = t.shape[1]
        q = self.q(self.nq(c)).view(B, M, self.heads, self.dk).transpose(1, 2)
        tn = self.nk(t)
        k = self.k(tn).view(B, H, self.heads, self.dk).transpose(1, 2)
        v = self.v(tn).view(B, H, self.heads, self.dk).transpose(1, 2)
        # Per-history-token bias [B, heads, 1, H]
        tb = self.type_bias[:, htype].permute(1, 0, 2)  # [B, heads, H]
        hb = (self.rec_bias.view(1, -1, 1) * hpos_log.view(1, 1, H) + tb + self.s2_bias.view(1, -1, 1) * hs2[:, None, :])[:, :, None, :]
        bias = (
            self.sim_scale.view(1, -1, 1, 1) * sim[:, None]
            + self.cat_bias.view(1, -1, 1, 1) * same[:, None]
            + hb
        )
        bias = bias.masked_fill(hpad[:, None, None, :], -1e4).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.o(out.transpose(1, 2).reshape(B, M, d))


class RichBiasBlockV2(nn.Module):
    """Self-attention over candidates with 8-channel pairwise bias: [cos_cc, same_cat, same_f2, same_f1, same_f3, df1, df4, df5]."""

    def __init__(self, d, heads, dropout, n_pair=8):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.pair_w = nn.Parameter(torch.zeros(heads, n_pair))
        nn.init.normal_(self.pair_w, std=0.08)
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


class MegaRankerV2(nn.Module):
    def __init__(
        self,
        d=320,
        heads=8,
        set_layers=4,
        hist_layers=1,
        dropout=0.10,
        max_hist=256,
        use_g16=True,
        st_drop=0.25,
        g_drop=0.25,
        pos_aux=True,
        pos_pair=True,
        phi_knots=None,
    ):
        super().__init__()
        self.cfg = dict(
            d=d, heads=heads, set_layers=set_layers, hist_layers=hist_layers, dropout=dropout,
            max_hist=max_hist, use_g16=use_g16, st_drop=st_drop, g_drop=g_drop,
            pos_aux=pos_aux, pos_pair=pos_pair,
        )
        self.use_g16 = use_g16
        self.st_drop = st_drop
        self.g_drop = g_drop

        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("dec90", torch.tensor(0.90 ** np.arange(max_hist), dtype=torch.float32))
        self.register_buffer("dec97", torch.tensor(0.97 ** np.arange(max_hist), dtype=torch.float32))
        self.register_buffer("hpos_log", torch.log1p(torch.arange(max_hist, dtype=torch.float32)) / 5.5)

        self.item = nn.Linear(128, d)
        self.ccat = nn.Embedding(N_CAT, d)
        self.hcat = nn.Embedding(N_CAT, d)
        self.htype = nn.Embedding(N_TYPE, d)
        self.hsrc = nn.Embedding(N_SRC, d)
        self.hact = nn.Embedding(N_TYPE * N_SRC, d)  # joint (type, source) interaction!
        self.hpos = nn.Embedding(max_hist, d)
        self.hmiss = nn.Parameter(torch.zeros(d))

        self.fbins = nn.ModuleList([nn.Embedding(68, d // 2) for _ in range(5)])
        self.fbin_proj = nn.Linear(5 * (d // 2), d)

        # Explicit 128-dim Hadamard interaction tower
        self.hadamard = nn.Sequential(
            nn.Linear(128 * 5, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.u_tok = nn.Linear(128 * 3, d)

        # Clean scalar count (NO noisy rank_feats!):
        # Base: cf(5) + f_phys(5) + cmiss(1) + ucos(1) + cenorm(1) + cos_h90/97/tx(3) = 16
        # Hist: max(all,8,32)(3) + per_type(11) + top5(5) + same_sim(1) + same_cnt_l(1) + same_share(1) + mean_sim(1)
        #       + att_lse/logpos/tx/s2(4) + s2_maxsim(1) + tx_maxsim(1) = 29
        # Feed meta: log_m, log_h, hour_sin, hour_cos = 4
        # Stats (st_*): 4 rates + 4 ctrs + 2 has + 1 sdays = 11
        # Pop (pq_*): 3 rates + 2 ratios + 1 has + 1 share + 1 rank + 2 qgw = 10
        # Set graph + exact groups: top3_cc(3) + cnt_cc(3) + frac_cc(1) + mean_cc(1) + cat_share(1) + f2_share(1) + f1_share(1) = 11
        # Category-slate aggregates (clean, no noisy ranks): cat_mf1, cat_mf5, cat_xh1, cat_mucos, cat_xh1-feed_xh1, f1-cat_mf1, f5-cat_mf5 = 7
        # Causal g16 (if use_g16): 16 raw + 16 feed-zscored + 1 has_g = 33
        n_scalar = 16 + 29 + 4 + 11 + 10 + 11 + 7 + (33 if use_g16 else 0)
        self.scalar_in = nn.Sequential(nn.Linear(n_scalar, d), nn.LayerNorm(d), nn.GELU())
        self.dcn = DCNv2(d, layers=3, rank=64, dropout=dropout)

        self.in_norm = nn.LayerNorm(d)
        self.hist_blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(hist_layers)])
        self.cross1 = RichCrossAttention(d, heads, dropout)
        self.cross2 = RichCrossAttention(d, heads, dropout)
        self.mix = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

        self.set_blocks = nn.ModuleList([RichBiasBlockV2(d, heads, dropout, n_pair=8) for _ in range(set_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.pos_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3 + int(pos_pair))) if pos_aux else None
        self.pos_out = None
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

        htype = b["htype"].clamp(0, N_TYPE - 1)
        hsrc = b["hsrc"].clamp(0, N_SRC - 1)
        is_tx = (htype > 1).float()
        is_s2 = (hsrc == 2).float()

        w90 = (self.dec90[:H][None, :] * h_ok)[..., None]
        w97 = (self.dec97[:H][None, :] * h_ok)[..., None]
        wtx = (self.dec97[:H][None, :] * h_ok * is_tx)[..., None]
        h90 = F.normalize((he * w90).sum(1), dim=-1)
        h97 = F.normalize((he * w97).sum(1), dim=-1)
        htx = F.normalize((he * wtx).sum(1), dim=-1)

        sim = ce @ he.transpose(1, 2)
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

        ucos = ce @ u[:, :, None]
        ce_norm = b["ce"].float().norm(dim=-1, keepdim=True) / 400.0
        cos_h90 = ce @ h90[:, :, None]
        cos_h97 = ce @ h97[:, :, None]
        cos_htx = ce @ htx[:, :, None]
        feats = [cf, f_phys, b["cmiss"][..., None], ucos, ce_norm, cos_h90, cos_h97, cos_htx]

        hcount = b["h"].clamp(min=1).float()[:, None, None]
        hmax1 = simm.amax(-1, keepdim=True).clamp(min=-1)
        feats += [
            hmax1,
            simm[:, :, : min(8, H)].amax(-1, keepdim=True).clamp(min=-1),
            simm[:, :, : min(32, H)].amax(-1, keepdim=True).clamp(min=-1),
        ]
        type_hot = F.one_hot(htype, N_TYPE).float() * hvalid[..., None]
        per_type = (simm[:, :, None, :] - (1.0 - type_hot.transpose(1, 2))[:, None] * 2.0).amax(-1).clamp(min=-1)
        k_top = min(5, H)
        top5 = F.pad(simm.topk(k_top, dim=-1).values.clamp(min=-1), (0, 5 - k_top), value=-1.0)
        same_sim = (simm - (1.0 - same) * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        same_cnt = same.sum(-1, keepdim=True)
        s2_sim = (simm - (1.0 - is_s2 * hvalid)[:, None] * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        tx_sim = (simm - (1.0 - is_tx * hvalid)[:, None] * 2.0).amax(-1, keepdim=True).clamp(min=-1)

        att_logits = (simm * 8.0).masked_fill(hpad_attn[:, None, :], -1e4)
        att_p = att_logits.softmax(-1) * h_ok[:, None, :]
        att_p = att_p / att_p.sum(-1, keepdim=True).clamp(min=1e-6)
        att_lse = torch.logsumexp(att_logits, dim=-1, keepdim=True).clamp(min=-10.0) / 8.0
        att_logpos = (att_p * self.hpos_log[:H][None, None, :]).sum(-1, keepdim=True)
        att_tx = (att_p * is_tx[:, None, :]).sum(-1, keepdim=True)
        att_s2 = (att_p * is_s2[:, None, :]).sum(-1, keepdim=True)

        feats += [
            per_type, top5, same_sim, torch.log1p(same_cnt) / 5.0, same_cnt / hcount,
            (sim * hvalid[:, None]).sum(-1, keepdim=True) / hcount,
            att_lse, att_logpos, att_tx, att_s2, s2_sim, tx_sim,
        ]

        ones = torch.ones(B, M, 1, device=dev)
        hr_rad = b["hour"] * (2.0 * math.pi / 24.0)
        feats += [
            ones * (b["m"].float().log()[:, None, None] / 5.0),
            ones * (torch.log1p(b["h"].float())[:, None, None] / 5.0),
            ones * hr_rad.sin()[:, None, None],
            ones * hr_rad.cos()[:, None, None],
        ]

        # Item-level Staleness-Dropout on st_* (mimics test's 46.2% fresh st_ic==0!)
        days = b["sdays"].clamp(min=1.0)[:, None, None] / 5.0
        cs = b["cs"]
        if self.training and self.st_drop > 0.0:
            keep_item = (torch.rand(B, M, 1, device=dev) >= self.st_drop).float()
            cs = cs * keep_item
        else:
            keep_item = torch.ones(B, M, 1, device=dev)
        cnt_s = torch.expm1(cs)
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

        # Rate-normalized pq_*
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

        # Candidate-candidate graph & exact f1/f2/f3/cat groups
        eye = torch.eye(M, device=dev)[None]
        vm = cvalid[:, :, None] * cvalid[:, None, :] * (1.0 - eye)
        others = (b["m"].float() - 1).clamp(min=1)[:, None, None]
        cc = (ce @ ce.transpose(1, 2)) * vm
        csame = ((b["ccat"][:, :, None] == b["ccat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * vm
        sf2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-6) & (f2[:, :, None] > 0)).float() * vm
        sf1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-6).float() * vm
        sf3 = (((f3[:, :, None] - f3[:, None, :]).abs() < 1e-6) & (f3[:, :, None] > 0)).float() * vm

        ccm = cc - (1.0 - cvalid[:, None] * (1.0 - eye)) * 2.0 - b["cmiss"][:, None] * 2.0
        k3 = min(3, M)
        top3_cc = F.pad(ccm.topk(k3, dim=-1).values.clamp(min=-1), (0, 3 - k3), value=-1.0)
        cnt_cc = (ccm[..., None] > ccm.new_tensor([0.5, 0.7, 0.9])).float().sum(-2)
        feats += [
            top3_cc, torch.log1p(cnt_cc) / 5.0, cnt_cc[..., :1] / others, cc.sum(-1, keepdim=True) / others,
            csame.sum(-1, keepdim=True) / others, sf2.sum(-1, keepdim=True) / others, sf1.sum(-1, keepdim=True) / others,
        ]

        # Clean category-slate context (NO noisy within-feed percentile ranks!)
        csame_incl = csame + eye * cvalid[:, :, None]
        cat_cnt = csame_incl.sum(-1, keepdim=True).clamp(min=1.0)
        cat_mf1 = (csame_incl * f1[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mf5 = (csame_incl * f5[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mucos = (csame_incl * ucos[:, None, :, 0]).sum(-1, keepdim=True) / cat_cnt
        h1_2d = hmax1.squeeze(-1)
        cat_xh1 = (h1_2d[:, None, :] - (1.0 - csame_incl) * 2.0).amax(-1, keepdim=True).clamp(min=-1.0)
        feed_xh1 = (h1_2d - (1.0 - cvalid) * 2.0).amax(-1, keepdim=True)[:, :, None]
        feats += [cat_mf1, cat_mf5, cat_xh1, cat_mucos, cat_xh1 - feed_xh1, f1[..., None] - cat_mf1, f5[..., None] - cat_mf5]

        # Causal 16-dim global signals with BOTH feed-level AND item-level staleness dropout!
        if self.use_g16:
            cg = b["cg"] if "cg" in b else torch.zeros(B, M, 16, device=dev)
            if self.training:
                keep_f = (torch.rand(B, 1, 1, device=dev) >= self.g_drop).float()
                keep_g = keep_f * keep_item  # tied to item staleness dropout!
            else:
                keep_g = torch.ones(B, M, 1, device=dev)
            cg = cg * keep_g
            cg_m = (cg * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_v = (((cg - cg_m) ** 2) * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_z = ((cg - cg_m) / (cg_v.sqrt() + 0.05)).clamp(-4.0, 4.0) * cvalid[..., None]
            has_g = (b["sdays"][:, None, None] > 0.5).float() * keep_g
            feats += [cg.clamp(-6.0, 6.0), cg_z, has_g]

        scalars = torch.cat(feats, dim=-1)
        h_num = self.dcn(self.scalar_in(scalars))

        bins = (cf * self.knot_mult).round().long().clamp(0, 67)
        h_bin = self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))

        h_had = self.hadamard(torch.cat([
            ce,
            ce * u[:, None, :],
            ce - u[:, None, :],
            ce * h90[:, None, :],
            ce * htx[:, None, :],
        ], dim=-1))

        c = self.in_norm(self.item(ce) + self.ccat(b["ccat"]) + h_num + h_bin + h_had)

        t = (
            self.item(he) + self.hcat(b["hcat"]) + self.htype(htype) + self.hsrc(hsrc)
            + self.hact(htype * N_SRC + hsrc) + self.hpos(torch.arange(H, device=dev))[None]
            + b["hmiss"][..., None] * self.hmiss
        )
        for blk in self.hist_blocks:
            t = blk(t, hpad_attn)

        has_hist = (~no_hist).float()[:, :, None]
        hpl = self.hpos_log[:H]
        c = c + self.drop(self.cross1(c, t, sim, same, hpl, htype, is_s2, hpad_attn)) * has_hist
        c = c + self.drop(self.cross2(c, t, sim, same, hpl, htype, is_s2, hpad_attn)) * has_hist
        c = c + self.mix(c)

        uu = self.u_tok(torch.cat([u, h90, htx], dim=-1))

        df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-1.0, 1.0) * vm
        df4 = (f4[:, :, None] - f4[:, None, :]).clamp(-1.0, 1.0) * vm
        df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0) * vm
        pair_c = torch.stack([cc, csame, sf2, sf1, sf3, df1, df4, df5], dim=-1)
        pair_full = F.pad(pair_c, (0, 0, 1, 0, 1, 0), value=0.0)

        x = torch.cat([uu[:, None], c], dim=1)
        pad = F.pad(cpad, (1, 0), value=False)
        for blk in self.set_blocks:
            x = blk(x, pad, pair_full)

        out = x[:, 1:].float()
        if self.pos_head is not None:
            with torch.autocast(device_type=out.device.type, enabled=False):
                self.pos_out = self.pos_head(out)
        with torch.autocast(device_type=out.device.type, enabled=False):
            logits = self.head(out).squeeze(-1)
            return logits, cpad


def run_model(model, b, with_pad=False):
    if next(model.parameters()).device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, cpad = model(b)
        logits = logits.float()
    else:
        logits, cpad = model(b)
    return (logits, cpad) if with_pad else logits


@torch.inference_mode()
def predict_v2(model, split, feeds, budget, workers, max_hist):
    model.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    dev = next(model.parameters()).device
    for b in mega_loader(split, batches, max_hist, workers):
        feeds_b = b.pop("feeds").numpy()
        logits = run_model(model, to_device(b, dev)).float().cpu().numpy()
        for row, feed in enumerate(feeds_b):
            scores[split.co[feed] : split.co[feed + 1]] = logits[row, : split.m[feed]]
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="artifacts/nn")
    p.add_argument("--data", default="data/competition")
    p.add_argument("--f32-dir", default="/data/avito_v042/f32")
    p.add_argument("--g16-dir", default="/data/avito_v042/global16")
    p.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--resume", type=Path, help="Resume optimizer+ema+step from last.pt for seamless pilot->full continuation")
    p.add_argument("--epochs", type=float, default=12.0)
    p.add_argument("--stop-step", type=int, default=0, help="If >0, stop early at this step (for fast apples-to-apples pilot!)")
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--budget", type=int, default=9000)
    p.add_argument("--d", type=int, default=320)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--set-layers", type=int, default=4)
    p.add_argument("--hist-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--max-hist", type=int, default=256)
    p.add_argument("--use-g16", type=int, default=1)
    p.add_argument("--st-drop", type=float, default=0.25)
    p.add_argument("--g-drop", type=float, default=0.25)
    p.add_argument("--bce", type=float, default=1.0)
    p.add_argument("--listwise", type=float, default=0.04)
    p.add_argument("--feed-bal", type=float, default=0.0)
    p.add_argument("--pos-aux", type=float, default=1.25)
    p.add_argument("--pos-pair", type=float, default=1.0)
    p.add_argument("--min-adv", type=float, default=-1.0)
    p.add_argument("--ema", type=float, default=0.9998)
    p.add_argument("--eval-every", type=int, default=8000)
    p.add_argument("--ram", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--predict-feeds", type=Path)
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
    g16_dir = a.g16_dir if a.use_g16 else None
    val = MegaSplit(a.root, a.data, "val", a.f32_dir, g16_dir, mmap=False)
    val_feeds = np.arange(len(val))
    fit_v, tune_v, late_v = val_splits(a.root)
    llong_v = late_v & (val.m > 150)

    if a.resume and a.resume.exists():
        ck = torch.load(a.resume, weights_only=False, map_location="cpu")
        model = MegaRankerV2(**ck["cfg"], phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        print(f"Resuming MegaRankerV2 from {a.resume} (step={ck.get('step', 0)})", flush=True)
    elif a.init and a.init.exists():
        ck = torch.load(a.init, weights_only=False, map_location="cpu")
        model = MegaRankerV2(**ck["cfg"], phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        print(f"Initialized MegaRankerV2 from {a.init}", flush=True)
    else:
        model = MegaRankerV2(
            d=a.d, heads=a.heads, set_layers=a.set_layers, hist_layers=a.hist_layers,
            dropout=a.dropout, max_hist=a.max_hist, use_g16=bool(a.use_g16),
            st_drop=a.st_drop, g_drop=a.g_drop, pos_aux=(a.pos_aux > 0), pos_pair=(a.pos_pair > 0),
            phi_knots=phi_knots,
        ).to(dev)

    print(f"MegaRankerV2 params: {sum(x.numel() for x in model.parameters()):,} on {dev}", flush=True)

    if a.predict_only:
        if a.predict_feeds is not None:
            tr = MegaSplit(a.root, a.data, "train", a.f32_dir, g16_dir, mmap=True)
            feeds = np.load(a.predict_feeds)
            sc = predict_v2(model, tr, feeds, a.budget * 2, a.workers, a.max_hist)
            rows = np.concatenate([np.arange(tr.co[f], tr.co[f + 1]) for f in feeds])
            out_p = a.predict_out or (a.output / "train_subset_scores.npy")
            np.save(out_p, sc[rows])
            print(f"Saved {len(rows):,} train subset scores to {out_p}", flush=True)
            return
        vsc = predict_v2(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist)
        nd = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
        print(f"VAL all={nd.mean():.6f} fit={nd[fit_v].mean():.6f} tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} ll={nd[llong_v].mean():.6f}", flush=True)
        np.save(a.output / "val_scores.npy", vsc)
        if a.predict_test:
            te = MegaSplit(a.root, a.data, "test", a.f32_dir, g16_dir, mmap=False)
            np.save(a.output / "test_scores.npy", predict_v2(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist))
        return

    train = MegaSplit(a.root, a.data, "train", a.f32_dir, g16_dir, mmap=not a.ram)
    train_feeds = np.arange(len(train))
    if a.min_adv >= 0.0:
        adv = np.load("artifacts/random_feeds/train_adv.npy")
        train_feeds = train_feeds[adv >= a.min_adv]

    decay = [x for x in model.parameters() if x.ndim > 1]
    rest = [x for x in model.parameters() if x.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr, fused=(dev.type == "cuda"))

    ep_batches = len(make_batches(train.m, train_feeds, a.budget, rng, shuffle=True))
    total_steps = max(1, int(round(ep_batches * a.epochs)))
    warm = min(1000, max(100, total_steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps))
    )
    ema = [x.detach().clone() for x in model.parameters()] if a.ema > 0 else None

    step, best_nd, best_qsm, log = 0, -1.0, 99.0, []
    if a.resume and a.resume.exists():
        step = int(ck.get("step", 0))
        best_nd = float(ck.get("best_nd", -1.0))
        best_qsm = float(ck.get("best_qsm", 99.0))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        if ema is not None and "ema" in ck:
            for e, sv in zip(ema, ck["ema"]):
                e.copy_(sv.to(dev))
        log = ck.get("log", [])

    print(f"Training MegaRankerV2 on {len(train_feeds):,} feeds, {ep_batches} b/ep, total={total_steps} (stop={a.stop_step}), step={step}", flush=True)
    t0 = time.time()

    def swap():
        if ema is not None:
            for x, e in zip(model.parameters(), ema):
                tmp = x.data.clone()
                x.data.copy_(e)
                e.copy_(tmp)

    def checkpoint(tag):
        nonlocal best_nd, best_qsm
        swap()
        vsc = predict_v2(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist)
        nd = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
        qa = qsm_loss_np(vsc, val.target, val.m, val.m > 0)
        ql = qsm_loss_np(vsc, val.target, val.m, late_v)
        rec = dict(
            step=step, tag=tag, minutes=round((time.time() - t0) / 60.0, 2),
            all=float(nd.mean()), fit=float(nd[fit_v].mean()), tune=float(nd[tune_v].mean()),
            late=float(nd[late_v].mean()), llong=float(nd[llong_v].mean()),
            qsm_all=qa, qsm_late=ql,
        )
        log.append(rec)
        print(
            f"  [{tag} step {step}/{total_steps} | {rec['minutes']:.1f}m] "
            f"NDCG all={rec['all']:.6f} fit={rec['fit']:.5f} tune={rec['tune']:.5f} late={rec['late']:.5f} ll={rec['llong']:.5f} | "
            f"QSM all={qa:.5f} late={ql:.5f}",
            flush=True,
        )
        if rec["all"] > best_nd:
            best_nd = rec["all"]
            torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "ndcg": best_nd, "qsm_all": qa}, a.output / "best.pt")
            np.save(a.output / "val_scores.npy", vsc)
        if qa < best_qsm:
            best_qsm = qa
            torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "ndcg": rec["all"], "qsm_all": qa}, a.output / "best_qsm.pt")
            np.save(a.output / "val_scores_qsm.npy", vsc)
        swap()
        # Save full resumable last.pt
        torch.save({
            "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()},
            "ema": [e.cpu() for e in ema] if ema is not None else None,
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "step": step, "best_nd": best_nd, "best_qsm": best_qsm, "log": log,
        }, a.output / "last.pt")
        (a.output / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}, indent=2))
        model.train()

    stop_at = a.stop_step if a.stop_step > 0 else total_steps
    ep = 0
    running, seen = 0.0, 0
    while step < stop_at:
        ep += 1
        batches = make_batches(train.m, train_feeds, a.budget, rng, shuffle=True)
        model.train()
        for b in mega_loader(train, batches, a.max_hist, a.workers):
            b.pop("feeds")
            b = to_device(b, dev)
            logits, cpad = run_model(model, b, with_pad=True)
            loss = loss_fn(logits, b["y"], cpad, a.bce, a.listwise, feed_bal=a.feed_bal, soft=False)
            if model.pos_head is not None and a.pos_aux > 0 and "cpos" in b:
                pl, _, _ = pos_loss(model.pos_out, b["cpos"], cpad, b["m"])
                loss = loss + a.pos_aux * pl
                if a.pos_pair > 0:
                    loss = loss + a.pos_pair * pos_pair_loss(model.pos_out, b["cpos"], cpad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                d_ema = min(a.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [x.data for x in model.parameters()], 1.0 - d_ema)
            running = running + loss.detach()
            seen += 1
            if step % 500 == 0:
                print(f"  ep {ep} step {step}/{stop_at} loss={float(running)/seen:.5f} lr={sched.get_last_lr()[0]:.2e} {(time.time()-t0)/(step - (int(ck.get('step',0)) if a.resume and a.resume.exists() else 0)):.3f}s/st", flush=True)
                running, seen = 0.0, 0
            if step % a.eval_every == 0 or step == stop_at:
                checkpoint(f"ep{ep}")
                running, seen = 0.0, 0
            if step >= stop_at:
                break

    if a.predict_test:
        ckb = torch.load(a.output / "best.pt", weights_only=True, map_location=dev)
        model.load_state_dict(ckb["state"])
        te = MegaSplit(a.root, a.data, "test", a.f32_dir, g16_dir, mmap=False)
        np.save(a.output / "test_scores.npy", predict_v2(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist))
        if (a.output / "best_qsm.pt").exists():
            ckq = torch.load(a.output / "best_qsm.pt", weights_only=True, map_location=dev)
            model.load_state_dict(ckq["state"])
            np.save(a.output / "test_scores_qsm.npy", predict_v2(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist))
        print(f"Saved test_scores.npy & test_scores_qsm.npy in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
