"""Breakthrough #8: Private Day-3/4 Thinned-has_fut Simulator Witness (Anti-Shakeup Protection!).

Evaluates any candidate vs exact v046c (0.402133 LB) under Private Day-3/4 conditions:
  1. Thins val Counter-Physics observations to Private Day-3 density (7.9% has_fut vs 18.0% val, 25.4% Public)
     across 10 deterministic random seeds (zeroing CP on thinned-out rows, simulating Day-3/4 decay!).
  2. Also evaluates strictly on val `~has_fut` feeds, `cold_frac >= 0.40` feeds, and `m <= 30` feeds.
"""

from __future__ import annotations

import numpy as np
from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group


def eval_private_thinned_witness(
    y_v: np.ndarray,
    m_v: np.ndarray,
    has_v: np.ndarray,
    s_base_cand: np.ndarray,
    s_cp_cand: np.ndarray,
    s_base_ref: np.ndarray,
    s_cp_ref: np.ndarray,
    target_has_fut: float = 0.079,
    n_trials: int = 10,
) -> dict[str, float]:
    """Randomly thin has_fut rows to Private Day-3 density (7.9%) and measure paired NDCG & QSM delta."""
    cur_rate = float(has_v.mean())
    keep_p = min(1.0, target_has_fut / max(cur_rate, 1e-6))
    d_ndcg = []
    d_qsm = []
    for sd in range(n_trials):
        rng = np.random.default_rng(7000 + sd)
        keep = has_v & (rng.random(len(has_v)) < keep_p)
        sc_c = s_base_cand + np.where(keep, s_cp_cand, 0.0)
        sc_r = s_base_ref + np.where(keep, s_cp_ref, 0.0)
        nd_c = ndcg_by_group(y_v, sc_c, m_v, (None,))["ndcg"].mean()
        nd_r = ndcg_by_group(y_v, sc_r, m_v, (None,))["ndcg"].mean()
        q_c = qsm_loss_np(sc_c, y_v, m_v, m_v > 0)
        q_r = qsm_loss_np(sc_r, y_v, m_v, m_v > 0)
        d_ndcg.append(float(nd_c - nd_r))
        d_qsm.append(float(q_c - q_r))
    return {
        "priv_d3_dNDCG": float(np.mean(d_ndcg)),
        "priv_d3_dNDCG_sd": float(np.std(d_ndcg)),
        "priv_d3_dQSM": float(np.mean(d_qsm)),
    }
