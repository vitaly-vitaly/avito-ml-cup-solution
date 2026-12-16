"""PyTorch-2.4-compatible exact Muon optimizer + WSD schedule (verified against PyTorch 2.15 torch.optim.Muon).

Matches PyTorch's native ``torch.optim.Muon`` (Keller Jordan's quintic Newton-Schulz orthogonalization
with ``adjust_lr_fn="match_rms_adamw"``) so it runs identically on both RunPod (PyTorch 2.4.1) and
newer PyTorch versions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

DEFAULT_NS_COEFFS = (3.4445, -4.7750, 2.0315)
DEFAULT_NS_STEPS = 5
DEFAULT_EPS = 1e-7
FINAL_LR_FRACTION = 0.03
ADAMW_BETAS = (0.9, 0.98)
MUON_MOMENTUM = 0.95


def zeropower_via_newtonschulz(
    grad: Tensor,
    ns_coefficients: tuple[float, float, float] = DEFAULT_NS_COEFFS,
    ns_steps: int = DEFAULT_NS_STEPS,
    eps: float = DEFAULT_EPS,
) -> Tensor:
    """Quintic Newton-Schulz iteration to orthogonalize a 2D gradient matrix in bfloat16."""
    assert grad.ndim == 2, f"Muon requires 2D matrix, got {grad.shape}"
    a, b, c = ns_coefficients
    x = grad.to(dtype=torch.bfloat16, copy=True)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = x @ x.T
        gram_upd = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_upd, x, beta=a)
    if transposed:
        x = x.T
    return x


def adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    A, B = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(A, B))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(A / B)
    else:
        ratio = 1.0
    return lr * ratio


class MuonCompat(torch.optim.Optimizer):
    """Exact port of PyTorch's native ``torch.optim.Muon`` for PyTorch 2.4+, with optional 2025/2026 NorMuon row-RMS normalization."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        weight_decay: float = 0.02,
        momentum: float = MUON_MOMENTUM,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = DEFAULT_NS_COEFFS,
        eps: float = DEFAULT_EPS,
        ns_steps: int = DEFAULT_NS_STEPS,
        adjust_lr_fn: str | None = "match_rms_adamw",
        normuon: bool = False,
        normuon_beta2: float = 0.95,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
            normuon=normuon,
            normuon_beta2=normuon_beta2,
        )
        super().__init__(params, defaults)
        for g in self.param_groups:
            for p in g["params"]:
                if p.ndim != 2:
                    raise ValueError(f"MuonCompat only supports 2D params, got {p.size()}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr = float(g["lr"])
            wd = float(g["weight_decay"])
            mom = float(g["momentum"])
            nesterov = bool(g["nesterov"])
            ns_coeffs = g["ns_coefficients"]
            ns_steps = int(g["ns_steps"])
            eps = float(g["eps"])
            adj = g["adjust_lr_fn"]
            normuon = bool(g["normuon"])
            beta2 = float(g["normuon_beta2"])
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1.0 - mom)
                upd = grad.lerp(buf, mom) if nesterov else buf
                upd = zeropower_via_newtonschulz(upd, ns_coeffs, ns_steps, eps)
                if normuon:
                    # NorMuon (neuron-wise adaptive row-RMS scaling preserving Frobenius norm!)
                    u32 = upd.float()
                    if "v_row" not in state:
                        state["v_row"] = torch.ones(u32.size(0), 1, device=u32.device, dtype=torch.float32) * u32.pow(2).mean()
                    v_row = state["v_row"]
                    v_row.lerp_(u32.pow(2).mean(dim=1, keepdim=True), 1.0 - beta2)
                    n_before = u32.norm().clamp_min(eps)
                    u_normed = u32 / v_row.sqrt().clamp_min(eps)
                    upd = (u_normed * (n_before / u_normed.norm().clamp_min(eps))).to(upd.dtype)
                step_lr = adjust_lr(lr, adj, p.shape)
                p.mul_(1.0 - lr * wd)
                p.add_(upd, alpha=-step_lr)
        return loss


def muon_parameter_names(model: nn.Module) -> set[str]:
    """Hidden 2D weight matrices: weights of nn.Linear layers with min(shape) > 1."""
    return {
        f"{name}.weight"
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and min(mod.weight.shape) > 1
    }


def build_muon_adamw(
    model: nn.Module,
    learning_rate: float = 2e-3,
    weight_decay: float = 0.02,
    use_native_if_available: bool = True,
    normuon: bool = False,
) -> list[torch.optim.Optimizer]:
    """Return [AdamW, Muon/NorMuon] matching hivaze's exact optimizer split."""
    to_muon = muon_parameter_names(model)
    rest = [(n, p) for n, p in model.named_parameters() if p.requires_grad and n not in to_muon]
    decay = [p for _, p in rest if p.ndim >= 2]
    no_decay = [p for _, p in rest if p.ndim < 2]
    muon_params = [p for n, p in model.named_parameters() if p.requires_grad and n in to_muon]
    adamw = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=learning_rate,
        betas=ADAMW_BETAS,
        fused=torch.cuda.is_available(),
    )
    if normuon:
        muon = MuonCompat(
            muon_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=MUON_MOMENTUM,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
            normuon=True,
        )
    else:
        MuonCls = torch.optim.Muon if (use_native_if_available and hasattr(torch.optim, "Muon")) else MuonCompat
        muon = MuonCls(
            muon_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=MUON_MOMENTUM,
            nesterov=True,
            adjust_lr_fn="match_rms_adamw",
        )
    return [adamw, muon]


def set_lr(optimizers: list[torch.optim.Optimizer], lr: float) -> None:
    for opt in optimizers:
        for g in opt.param_groups:
            g["lr"] = lr


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup -> Constant Plateau -> 1 - sqrt(progress) Cooldown to 3% of peak LR."""

    total_steps: int
    peak: float
    warmup_steps: int
    cooldown_start: int

    @classmethod
    def from_fraction(
        cls,
        total_steps: int,
        peak: float,
        warmup_steps: int = 500,
        cooldown_fraction: float = 0.2,
    ) -> WSDSchedule:
        return cls(total_steps, peak, warmup_steps, int(round((1.0 - cooldown_fraction) * total_steps)))

    def lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.peak * (step + 1) / max(1, self.warmup_steps)
        if step < self.cooldown_start:
            return self.peak
        prog = (step - self.cooldown_start) / max(1, self.total_steps - self.cooldown_start)
        return self.peak * (FINAL_LR_FRACTION + (1.0 - FINAL_LR_FRACTION) * (1.0 - math.sqrt(min(1.0, max(0.0, prog)))))

    def in_cooldown(self, step: int) -> bool:
        return step >= self.cooldown_start

    def decay_left(self, step: int) -> float:
        return (self.lr(step) / self.peak - FINAL_LR_FRACTION) / (1.0 - FINAL_LR_FRACTION)

    def pos_weight(self, step: int, start: float = 0.5, end: float = 0.1) -> float:
        if not self.in_cooldown(step):
            return start
        return end + (start - end) * self.decay_left(step)
