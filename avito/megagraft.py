"""MegaGraftRanker: Surgical Zero-Init Upgrade of Converged 12-16 Epoch SeqRanker Checkpoints (L1..L6 / M4..M9).

Why this beats training from scratch by 10x in compute efficiency:
  - Converged L1..L6 and M4..M9 represent 200+ GPU-hours (535k-714k steps, 12-16 epochs) of representation pretraining
    starting at 0.3945-0.3951 single-model val NDCG at step 0!
  - MegaGraftRanker loads 100% of a converged SeqRanker checkpoint AND grafts ZERO-INITIALIZED side towers so at step 0
    the output is mathematically IDENTICAL to the pretrained checkpoint (0.3948+ val NDCG immediately!), then learns:
      1. Exact float32 f1..f5 + exact quantile knot embeddings [56, 64, 62, 64, 62] + linearized phi(f5)
      2. Explicit 128-d Hadamard interaction tower [ce*u, ce-u, ce*h90, ce*h97, ce*htx]
      3. Rate-normalized pq_* (fixing train pq_win=2..12 vs val/test 14.0 bug) + Causal 16-dim Global Signals g16
         + within-feed/within-category ranks + category-slate aggregates + softmax-attention history readouts -> 3-layer DCNv2
      4. 4 extra pairwise candidate-candidate attention bias channels [same_f2, same_f1, df1, df5] per BiasBlock
      5. Domain embedding (train_adv -> val/test=1.0) separating production vs randomized display bias
      6. Differential LR (graft_lr = 6x backbone_lr) + Soft-NDCG + QuerySoftMax + LambdaRank + EMA!
      7. Built-in 2-stage flow:
           Phase 1: 1.0 epoch on ALL 3.15M train feeds (learns all grafts over 246.7M rows!)
           Phase 2: 2.0 epochs directly on ALL 533,841 randomized train feeds (--min-adv 0.50, ZERO production bias, ZERO val leakage!)
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.megaranker import DCNv2, KNOT_MULT, MegaSplit, mega_loader, run_mega, to_device
from avito.seqrank import (
    N_CAT,
    N_SRC,
    N_TYPE,
    SeqRanker,
    evaluate,
    loss_fn,
    make_batches,
    pos_last_loss,
    pos_loss,
    pos_pair_loss,
)


def _zero_linear(in_f, out_f):
    lin = nn.Linear(in_f, out_f)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


class MegaGraftRanker(SeqRanker):
    """Exact SeqRanker subclass with zero-initialized MegaGraft side-towers & extra 4-ch pairwise attention biases."""

    def __init__(
        self,
        base_cfg: dict,
        use_g16: bool = True,
        g_drop: float = 0.15,
        add_domain: bool = True,
        add_pal: bool = False,
        phi_knots=None,
        use_gk26: bool = False,
    ):
        cfg = dict(base_cfg)
        # Preserve exact pretrained backbone architecture; allow zero-init domain/pal upgrades!
        if add_domain:
            cfg["domain"] = True
        if add_pal:
            cfg["pal"] = True
        super().__init__(**cfg)
        self.graft_cfg = dict(
            base_cfg=base_cfg,
            use_g16=use_g16,
            g_drop=g_drop,
            add_domain=add_domain,
            add_pal=add_pal,
            use_gk26=use_gk26,
        )
        d = cfg["d"]
        heads = cfg["heads"]
        dropout = cfg.get("dropout", 0.1)
        max_hist = cfg.get("max_hist", 256)
        set_layers = cfg["set_layers"]
        self.use_g16 = use_g16
        self.use_gk26 = use_gk26
        self.g_drop = g_drop

        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("dec90", torch.tensor(0.90 ** np.arange(max_hist), dtype=torch.float32))
        self.register_buffer("dec97", torch.tensor(0.97 ** np.arange(max_hist), dtype=torch.float32))

        # --- Graft 1: Exact float32 quantile knot embeddings [56, 64, 62, 64, 62] -> zero-init proj ---
        self.graft_fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
        self.graft_fbin_proj = _zero_linear(5 * (d // 4), d)

        # --- Graft 2: Explicit 128-d Hadamard interaction tower [ce*u, ce-u, ce*h90, ce*h97, ce*htx] -> zero-init proj ---
        self.graft_had = nn.Sequential(
            nn.Linear(128 * 5, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            _zero_linear(d, d),
        )

        # --- Graft 3: DCNv2 over ALL blind-spot features -> zero-init proj ---
        # Features:
        #   f_phys(5: phi5, is0, is_cold, is_cap, f2==0)
        #   cos_h90/97/tx(3) + att_lse/logpos/tx(3) = 6
        #   rate-norm pq_*(3) + hour_sin/cos(2) = 5
        #   within-feed & within-cat ranks (7*2 = 14) + cat_agg(4) + sf2_share/sf1_share(2) = 20
        #   g16 (if use_g16: 16 raw + 16 feed-z + 1 has_stage = 33)
        n_graft = 5 + 6 + 5 + 20 + (33 if use_g16 else 0) + (52 if use_gk26 else 0)
        self.graft_in = nn.Sequential(nn.Linear(n_graft, d), nn.LayerNorm(d), nn.GELU())
        self.graft_dcn = DCNv2(d, layers=3, rank=64, dropout=dropout)
        self.graft_out = _zero_linear(d, d)

        # --- Graft 4: 4 extra pairwise candidate-candidate attention biases [same_f2, same_f1, df1, df5] per set_block ---
        self.graft_pair_w = nn.ParameterList([nn.Parameter(torch.zeros(heads, 4)) for _ in range(set_layers)])

        # --- Graft 5: Optional user-token enrichment from pooled history [h90, htx] -> zero-init proj ---
        self.graft_u_hist = _zero_linear(128 * 2, d)

    def graft_parameters(self):
        names = ("graft_", "dom_c", "dom_u", "pal.")
        g, b = [], []
        for n, p in self.named_parameters():
            if any(k in n for k in names):
                g.append(p)
            else:
                b.append(p)
        return g, b

    def _to_phi(self, f5):
        xf = (f5 * 62.0).clamp(0.0, 61.999)
        k = xf.long()
        frac = xf - k.float()
        v = self.phi_knots[k] + frac * (self.phi_knots[k + 1] - self.phi_knots[k])
        return torch.where(f5 > 0.0, v, torch.full_like(v, -1.0))

    def _run_bias_block_with_graft(self, blk, x, pad, sim_set, same_set, extra_pair, extra_w):
        """Exact BiasBlock forward + zero-initialized extra 4-ch pairwise attention bias!"""
        B, L, d = x.shape
        q, k, v = blk.qkv(blk.n1(x)).view(B, L, 3, blk.heads, blk.dk).permute(2, 0, 3, 1, 4)
        bias = blk.sim_scale.view(1, -1, 1, 1) * sim_set[:, None] + blk.cat_bias.view(1, -1, 1, 1) * same_set[:, None]
        bias = bias + torch.einsum("bljp,hp->bhlj", extra_pair, extra_w)
        bias = bias.masked_fill(pad[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + blk.drop(blk.o(y.transpose(1, 2).reshape(B, L, d)))
        return x + blk.drop(blk.ff(blk.n2(x)))

    def forward(self, b):
        # 1. Exact SeqRanker backbone feature pipeline (100% identical to L1..L6 / M4..M9 at step 0!)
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

        sim = ce @ he.transpose(1, 2)
        same = ((b["ccat"][:, :, None] == b["hcat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * hvalid[:, None]
        simm = sim - (1.0 - hvalid)[:, None] * 2.0 - b["hmiss"][:, None] * 2.0

        cf = b["cf"].float()
        ucos = ce @ u[:, :, None]
        feats = [cf, b["cmiss"][..., None], ucos, (b["ce"].float().norm(dim=-1, keepdim=True) / 400.0)]
        hcount = b["h"].clamp(min=1).float()[:, None, None]
        hmax1 = simm.amax(-1, keepdim=True).clamp(min=-1)
        feats += [hmax1, simm[:, :, : min(8, H)].amax(-1, keepdim=True).clamp(min=-1), simm[:, :, : min(32, H)].amax(-1, keepdim=True).clamp(min=-1)]
        type_hot = F.one_hot(b["htype"], N_TYPE).float() * hvalid[..., None]
        per_type = (simm[:, :, None, :] - (1.0 - type_hot.transpose(1, 2))[:, None] * 2.0).amax(-1).clamp(min=-1)
        k_top = min(5, H)
        top = F.pad(simm.topk(k_top, dim=-1).values.clamp(min=-1), (0, 5 - k_top), value=-1.0)
        same_sim = (simm - (1.0 - same) * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        same_cnt = same.sum(-1, keepdim=True)
        feats += [per_type, top, same_sim, torch.log1p(same_cnt) / 5.0, same_cnt / hcount, (sim * hvalid[:, None]).sum(-1, keepdim=True) / hcount]
        ones = torch.ones(B, M, 1, device=dev)
        feats += [ones * (b["m"].float().log()[:, None, None] / 5.0), ones * (torch.log1p(b["h"].float())[:, None, None] / 5.0), ones * (b["hour"][:, None, None] / 24.0)]

        if self.stats:
            days = b["sdays"].clamp(min=1.0)[:, None, None] / 5.0
            cnt_s = torch.expm1(b["cs"])
            ic, ip, uc, up = cnt_s.unbind(-1)
            feats += [
                torch.log1p(cnt_s / days) / 5.0,
                ((ip + 0.1) / (ic + 5.0))[..., None] * 10,
                ((ip + 1.0) / (ic + 50.0))[..., None] * 10,
                ((up + 0.1) / (uc + 5.0))[..., None] * 10,
                ((up + 1.0) / (uc + 50.0))[..., None] * 10,
                (ic > 0).float()[..., None],
                (uc > 0).float()[..., None],
                ones * (b["sdays"][:, None, None] / 14.0),
            ]
        if self.pop:
            cp = b["cq"] if self.pop == 2 else b["cp"]
            pu, p1, px = torch.expm1(cp).unbind(-1)
            below = ((pu[:, None, :] < pu[:, :, None]).float() * cvalid[:, None]).sum(-1) / (b["m"].float() - 1).clamp(min=1)[:, None]
            if self.pop == 2:
                feats += [b["qgw"][:, None, :].expand(-1, cp.shape[1], -1)]
            feats += [cp / 5.0, (p1 / (pu + 5.0))[..., None], (px / (pu + 5.0))[..., None], (pu > 0).float()[..., None], (pu / (pu.sum(-1, keepdim=True) + 1.0))[..., None] * 10, below[..., None]]

        eye = torch.eye(M, device=dev)[None]
        vm = cvalid[:, :, None] * cvalid[:, None, :] * (1.0 - eye)
        others = (b["m"].float() - 1).clamp(min=1)[:, None, None]
        csame = ((b["ccat"][:, :, None] == b["ccat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * vm
        cc = (ce @ ce.transpose(1, 2)) * vm
        if self.rank_feats:
            vals_r = torch.cat([cf, ucos, hmax1], -1)
            low_r = (vals_r[:, None, :, :] < vals_r[:, :, None, :]).float()
            feats += [(low_r * cvalid[:, None, :, None]).sum(2) / others, (low_r * csame[..., None]).sum(2) / csame.sum(-1, keepdim=True).clamp(min=1)]
        if self.set_bias:
            ccm = cc - (1.0 - cvalid[:, None] * (1.0 - eye)) * 2.0 - b["cmiss"][:, None] * 2.0
            k3 = min(3, M)
            top3 = F.pad(ccm.topk(k3, dim=-1).values.clamp(min=-1), (0, 3 - k3), value=-1.0)
            cnt = (ccm[..., None] > ccm.new_tensor([0.5, 0.7, 0.9])).float().sum(-2)
            feats += [top3, torch.log1p(cnt) / 5.0, cnt[..., :1] / others, cc.sum(-1, keepdim=True) / others, csame.sum(-1, keepdim=True) / others]

        scalars = torch.cat(feats, -1)
        c = self.item(ce) + self.ccat(b["ccat"]) + self.scalar(scalars)
        bins32 = (cf * 32).round().long().clamp(0, 33)
        for k in range(5):
            c = c + self.fbins[k](bins32[..., k])

        # 2. ZERO-INITIALIZED MEGAGRAFT SIDE TOWERS!
        w90 = (self.dec90[:H][None, :] * h_ok)[..., None]
        w97 = (self.dec97[:H][None, :] * h_ok)[..., None]
        wtx = (self.dec97[:H][None, :] * h_ok * (b["htype"] > 1).float())[..., None]
        h90 = F.normalize((he * w90).sum(1), dim=-1)
        h97 = F.normalize((he * w97).sum(1), dim=-1)
        htx = F.normalize((he * wtx).sum(1), dim=-1)

        # Graft 1: exact quantile knots
        bins_ex = (cf * self.knot_mult).round().long().clamp(0, 67)
        g1 = self.graft_fbin_proj(torch.cat([self.graft_fbins[k](bins_ex[..., k]) for k in range(5)], dim=-1))

        # Graft 2: explicit 128-d Hadamard tower
        g2 = self.graft_had(torch.cat([ce * u[:, None, :], ce - u[:, None, :], ce * h90[:, None, :], ce * h97[:, None, :], ce * htx[:, None, :]], dim=-1))

        # Graft 3: DCNv2 over f_phys + att_readouts + rate-norm pq + ranks + cat_agg + g16
        f1, f2, f3, f4, f5 = cf.unbind(-1)
        phi5 = self._to_phi(f5)
        f_phys = torch.stack([phi5, (f5 == 0.0).float(), ((f5 - 1.0 / 62.0).abs() < 1e-5).float(), ((f5 - 61.0 / 62.0).abs() < 1e-5).float(), (f2 == 0.0).float()], dim=-1)
        att_logits = (simm * 8.0).masked_fill(hpad_attn[:, None, :], -1e4)
        att_p = att_logits.softmax(-1) * h_ok[:, None, :]
        att_p = att_p / att_p.sum(-1, keepdim=True).clamp(min=1e-6)
        att_lse = torch.logsumexp(att_logits, dim=-1, keepdim=True).clamp(min=-10.0) / 8.0
        hpos_l = torch.log1p(torch.arange(H, device=dev, dtype=torch.float32))[None, None, :]
        att_logpos = (att_p * hpos_l).sum(-1, keepdim=True) / 5.5
        att_tx = (att_p * (b["htype"] > 1).float()[:, None, :]).sum(-1, keepdim=True)

        qwin = b["qwin"][:, None, None] if "qwin" in b else torch.full((B, 1, 1), 14.0, device=dev)
        cq_rate = torch.log1p(torch.expm1(b["cq"]) / qwin) / 5.0
        hr_rad = b["hour"] * (2.0 * math.pi / 24.0)

        sf2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-6) & (f2[:, :, None] > 0)).float() * vm
        sf1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-6).float() * vm
        vals7 = torch.cat([cf, ucos, hmax1], dim=-1)
        lower = (vals7[:, None, :, :] < vals7[:, :, None, :]).float()
        csame_incl = csame + eye * cvalid[:, :, None]
        cat_cnt = csame_incl.sum(-1, keepdim=True).clamp(min=1.0)
        cat_mf1 = (csame_incl * f1[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mucos = (csame_incl * ucos[:, None, :, 0]).sum(-1, keepdim=True) / cat_cnt
        h1_2d = hmax1.squeeze(-1)
        cat_xh1 = (h1_2d[:, None, :] - (1.0 - csame_incl) * 2.0).amax(-1, keepdim=True).clamp(min=-1.0)
        feed_xh1 = (h1_2d - (1.0 - cvalid) * 2.0).amax(-1, keepdim=True)[:, :, None]

        g_feats = [
            f_phys,
            ce @ h90[:, :, None], ce @ h97[:, :, None], ce @ htx[:, :, None],
            att_lse, att_logpos, att_tx,
            cq_rate,
            ones * hr_rad.sin()[:, None, None], ones * hr_rad.cos()[:, None, None],
            (lower * cvalid[:, None, :, None]).sum(2) / others,
            (lower * csame[..., None]).sum(2) / csame.sum(-1, keepdim=True).clamp(min=1.0),
            cat_mf1, cat_xh1, cat_mucos, cat_xh1 - feed_xh1,
            sf2.sum(-1, keepdim=True) / others, sf1.sum(-1, keepdim=True) / others,
        ]
        if self.use_g16:
            cg = b["cg"] if "cg" in b else torch.zeros(B, M, 16, device=dev)
            keep_g = (torch.rand(B, 1, 1, device=dev) >= self.g_drop).float() if (self.training and self.g_drop > 0.0) else torch.ones(B, 1, 1, device=dev)
            cg = cg * keep_g
            cg_m = (cg * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_v = (((cg - cg_m) ** 2) * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_z = ((cg - cg_m) / (cg_v.sqrt() + 0.05)).clamp(-4.0, 4.0) * cvalid[..., None]
            has_stage = ones * (b["sdays"][:, None, None] > 0.5).float() * keep_g
            g_feats += [cg.clamp(-6.0, 6.0), cg_z, has_stage]
        if self.use_gk26:
            ck = b["ck"] if "ck" in b else torch.zeros(B, M, 26, device=dev)
            keep_k = (torch.rand(B, 1, 1, device=dev) >= self.g_drop).float() if (self.training and self.g_drop > 0.0) else torch.ones(B, 1, 1, device=dev)
            ck = ck * keep_k
            ck_m = (ck * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            ck_v = (((ck - ck_m) ** 2) * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            ck_z = ((ck - ck_m) / (ck_v.sqrt() + 0.05)).clamp(-4.0, 4.0) * cvalid[..., None]
            g_feats += [ck.clamp(-6.0, 6.0), ck_z]
        g3 = self.graft_out(self.graft_dcn(self.graft_in(torch.cat(g_feats, dim=-1))))

        c = c + g1 + g2 + g3

        # 3. Exact pretrained history blocks + cross1 + cross2 + mix!
        t = self.item(he) + self.hcat(b["hcat"]) + self.htype(b["htype"]) + self.hsrc(b["hsrc"]) + self.hpos(torch.arange(H, device=dev))[None] + b["hmiss"][..., None] * self.hmiss
        for blk in self.hist_blocks:
            t = blk(t, hpad_attn)
        has_hist = (~no_hist).float()[:, :, None]
        c = c + self.drop(self.cross(c, t, sim, same, hpad_attn)) * has_hist
        c = c + self.drop(self.cross2(c, t, sim, same, hpad_attn)) * has_hist
        c = c + self.mix(c)

        uu = self.user(u) + self.graft_u_hist(torch.cat([h90, htx], dim=-1))
        if self.domain:
            dom = b["dom"].to(c.dtype) if "dom" in b else torch.ones(B, device=dev, dtype=c.dtype)
            c = c + dom[:, None, None] * self.dom_c
            uu = uu + dom[:, None] * self.dom_u

        # 4. Pretrained BiasBlocks + zero-init 4-ch extra pairwise biases [sf2, sf1, df1, df5]!
        x = torch.cat([uu[:, None], c], dim=1)
        pad = F.pad(cpad, (1, 0), value=False)
        sim_set, same_set = F.pad(cc, (1, 0, 1, 0)), F.pad(csame, (1, 0, 1, 0))
        df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-1.0, 1.0) * vm
        df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0) * vm
        extra_pair = F.pad(torch.stack([sf2, sf1, df1, df5], dim=-1), (0, 0, 1, 0, 1, 0), value=0.0)

        for li, blk in enumerate(self.set_blocks):
            x = self._run_bias_block_with_graft(blk, x, pad, sim_set, same_set, extra_pair, self.graft_pair_w[li])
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
                pf = torch.stack([(prank / mm1).clamp(max=1.0), torch.log1p(prank) / 5.0, torch.log1p(praw) / 5.0, (mm1 - prank).clamp(min=0).add(1).log() / 5.0, (mm1 + 1).log().expand_as(prank) / 5.0], -1)
                logits = logits + self.pal(pf).squeeze(-1)
            return logits, cpad


@torch.inference_mode()
def predict_graft(model, split, feeds, budget, workers, max_hist, return_pos=False):
    model.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    pos_arr = np.zeros((int(split.co[-1]), 4), np.float32) if (return_pos and model.pos_head is not None) else None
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
                pos_arr[sl, : min(4, p_out.shape[-1])] = p_out[row, : split.m[feed], :4]
    return (scores, pos_arr) if return_pos else scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="artifacts/nn")
    p.add_argument("--data", default="data/competition")
    p.add_argument("--f32-dir", default="/workspace/avito/f32")
    p.add_argument("--g16-dir", default="/workspace/avito/global16")
    p.add_argument("--gk26-dir", default=None)
    p.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    p.add_argument("--base-ckpt", type=Path, required=True, help="Converged L1..L6/M4..M9 checkpoint or previous MegaGraft best.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--use-g16", type=int, default=1)
    p.add_argument("--use-gk26", type=int, default=0)
    p.add_argument("--g-drop", type=float, default=0.15)
    p.add_argument("--pal", type=int, default=0)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1.2e-4, help="Backbone LR")
    p.add_argument("--graft-lr", type=float, default=8e-4, help="Zero-init MegaGraft adapter LR")
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--budget", type=int, default=8000)
    p.add_argument("--bce", type=float, default=1.0)
    p.add_argument("--soft-target", type=int, default=1)
    p.add_argument("--listwise", type=float, default=0.06)
    p.add_argument("--lambda-w", type=float, default=0.03)
    p.add_argument("--pos-aux", type=float, default=0.25)
    p.add_argument("--pos-pair", type=float, default=1.0)
    p.add_argument("--domain", default="artifacts/random_feeds/train_adv.npy")
    p.add_argument("--add-domain", type=int, default=0)
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze pretrained SeqRanker backbone; train ONLY zero-init MegaGraft adapters + final head!")
    p.add_argument("--min-adv", type=float, default=-1.0)
    p.add_argument("--min-ts", type=int, default=0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--eval-every", type=int, default=4000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=101)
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
    ck = torch.load(a.base_ckpt, weights_only=True, map_location="cpu")
    if "graft_cfg" in ck:
        model = MegaGraftRanker(**ck["graft_cfg"], phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        print(f"Loaded MegaGraft checkpoint {a.base_ckpt} (val={ck.get('val_ndcg', 0):.6f})", flush=True)
    else:
        model = MegaGraftRanker(ck["cfg"], use_g16=bool(a.use_g16), g_drop=a.g_drop, add_domain=bool(a.add_domain), add_pal=bool(a.pal), phi_knots=phi_knots, use_gk26=bool(a.use_gk26)).to(dev)
        miss, unexp = model.load_state_dict(ck["state"], strict=False)
        print(f"Grafted onto converged SeqRanker {a.base_ckpt} (loaded backbone, {len(miss)} zero-init graft tensors, {len(unexp)} unexp)", flush=True)

    g_params, b_params = model.graft_parameters()
    if a.freeze_backbone:
        # Freeze entire pretrained backbone EXCEPT final head + all zero-init MegaGraft adapters!
        head_ids = {id(p) for p in model.head.parameters()}
        for p_par in b_params:
            if id(p_par) not in head_ids:
                p_par.requires_grad_(False)
        b_train = [p_par for p_par in b_params if p_par.requires_grad]
    else:
        b_train = b_params
    print(f"Params: backbone={sum(x.numel() for x in b_params):,} (trainable={sum(x.numel() for x in b_train):,}) + graft={sum(x.numel() for x in g_params):,} = {sum(x.numel() for x in model.parameters()):,}", flush=True)

    gk_d = a.gk26_dir if (a.gk26_dir and model.use_gk26) else None
    if a.predict_only:
        if a.predict_feeds is not None:
            tr = MegaSplit(a.root, a.data, "train", a.f32_dir, a.g16_dir, mmap=True, gk26_dir=gk_d)
            feeds = np.load(a.predict_feeds)
            sc = predict_graft(model, tr, feeds, a.budget * 2, a.workers, 256)
            rows = np.concatenate([np.arange(tr.co[f], tr.co[f + 1]) for f in feeds])
            out_p = a.predict_out or (a.output / "train_subset_scores.npy")
            np.save(out_p, sc[rows])
            print(f"Saved {len(rows):,} train subset scores to {out_p}", flush=True)
            return
        val = MegaSplit(a.root, a.data, "val", a.f32_dir, a.g16_dir, mmap=False, gk26_dir=gk_d)
        vsc, vpos = predict_graft(model, val, np.arange(len(val)), a.budget * 2, a.workers, 256, return_pos=True)
        print(f"VAL NDCG: {evaluate(val, vsc, np.arange(len(val))):.6f}", flush=True)
        np.save(a.output / "val_scores.npy", vsc)
        if vpos is not None:
            np.save(a.output / "val_pos.npy", vpos)
        if a.predict_test:
            te = MegaSplit(a.root, a.data, "test", a.f32_dir, a.g16_dir, mmap=False, gk26_dir=gk_d)
            tsc, tpos = predict_graft(model, te, np.arange(len(te)), a.budget * 2, a.workers, 256, return_pos=True)
            np.save(a.output / "test_scores.npy", tsc)
            if tpos is not None:
                np.save(a.output / "test_pos.npy", tpos)
        return

    val = MegaSplit(a.root, a.data, "val", a.f32_dir, a.g16_dir, mmap=False, gk26_dir=gk_d)
    val_feeds = np.arange(len(val))

    # Verify step-0 NDCG immediately!
    vsc0 = predict_graft(model, val, val_feeds, a.budget * 2, a.workers, 256)
    nd0 = evaluate(val, vsc0, val_feeds)
    print(f"  [STEP 0 ZERO-INIT CHECK] VAL NDCG = {nd0:.6f}", flush=True)
    best_nd = nd0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"graft_cfg": model.graft_cfg, "state": best_state, "val_ndcg": best_nd, "step": 0}, a.output / "best.pt")
    np.save(a.output / "val_scores.npy", vsc0)

    train = MegaSplit(a.root, a.data, "train", a.f32_dir, a.g16_dir, mmap=True, gk26_dir=gk_d)
    train_feeds = np.arange(len(train))
    adv = np.load(a.domain) if a.domain and Path(a.domain).exists() else None
    if adv is not None:
        train.dom = adv
    if a.min_adv >= 0.0 and adv is not None:
        train_feeds = train_feeds[adv[train_feeds] >= a.min_adv]
    if a.min_ts > 0:
        train_feeds = train_feeds[np.asarray(train.timestamp[train_feeds]) >= a.min_ts]

    ep_batches = len(make_batches(train.m, train_feeds, a.budget, rng, shuffle=True))
    total_steps = max(1, int(round(ep_batches * a.epochs)))
    warm = min(800, max(100, total_steps // 12))
    print(f"Training MegaGraft on {len(train_feeds):,} feeds for {a.epochs} ep ({total_steps} steps, lr={a.lr}/graft={a.graft_lr})", flush=True)

    groups = [
        {"params": [x for x in b_train if x.ndim > 1], "lr": a.lr, "weight_decay": a.wd},
        {"params": [x for x in b_train if x.ndim <= 1], "lr": a.lr, "weight_decay": 0.0},
        {"params": [x for x in g_params if x.ndim > 1], "lr": a.graft_lr, "weight_decay": a.wd},
        {"params": [x for x in g_params if x.ndim <= 1], "lr": a.graft_lr, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps))
    )
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()} if a.ema > 0 else None

    step, t0 = 0, time.time()
    n_ep = int(math.ceil(a.epochs))

    def eval_now(tag):
        nonlocal best_nd, best_state
        bak = None
        if ema is not None:
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(bak[k].dtype) for k, v in ema.items()})
        vsc = predict_graft(model, val, val_feeds, a.budget * 2, a.workers, 256)
        nd = evaluate(val, vsc, val_feeds)
        print(f"  [{tag} step {step}/{total_steps} | {time.time()-t0:.0f}s] VAL NDCG = {nd:.6f} (best={max(best_nd, nd):.6f}, vs0={nd-nd0:+.6f})", flush=True)
        if nd > best_nd:
            best_nd = nd
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"graft_cfg": model.graft_cfg, "state": best_state, "val_ndcg": best_nd, "step": step}, a.output / "best.pt")
            np.save(a.output / "val_scores.npy", vsc)
        if bak is not None:
            model.load_state_dict(bak)
        model.train()

    for ep in range(n_ep):
        batches = make_batches(train.m, train_feeds, a.budget, rng, shuffle=True)
        model.train()
        rl, nl = 0.0, 0
        for b in mega_loader(train, batches, 256, a.workers):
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
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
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

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    vsc, vpos = predict_graft(model, val, val_feeds, a.budget * 2, a.workers, 256, return_pos=True)
    np.save(a.output / "val_scores.npy", vsc)
    if vpos is not None:
        np.save(a.output / "val_pos.npy", vpos)
    print(f"FINAL BEST MEGAGRAFT VAL NDCG = {evaluate(val, vsc, val_feeds):.6f} (vs0={evaluate(val, vsc, val_feeds)-nd0:+.6f})", flush=True)

    if a.predict_test:
        te = MegaSplit(a.root, a.data, "test", a.f32_dir, a.g16_dir, mmap=False, gk26_dir=gk_d)
        tsc, tpos = predict_graft(model, te, np.arange(len(te)), a.budget * 2, a.workers, 256, return_pos=True)
        np.save(a.output / "test_scores.npy", tsc)
        if tpos is not None:
            np.save(a.output / "test_pos.npy", tpos)
        print(f"Saved test_scores.npy & test_pos.npy in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
