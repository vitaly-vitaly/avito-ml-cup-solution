"""Regression checks for chronology, feed boundaries and position-free scoring."""

import numpy as np
import torch

from tools.exposure_semantics import exposure_cell
from tools.semantic_sequence import PAD, L, Ranker
from tools.shortlist_choice import flat_rows


def test_exposure_cells_permute_with_their_candidates():
    sizes = np.array([3, 5])
    pos = np.array([2, 0, 1, 10, 20, 4, 0, 2], dtype=np.int16)
    perm = np.array([1, 2, 0, 6, 3, 7, 4, 5])
    np.testing.assert_array_equal(exposure_cell(pos[perm], sizes), exposure_cell(pos, sizes)[perm])
    np.testing.assert_array_equal(flat_rows([1, 0], sizes), [3, 4, 5, 6, 7, 0, 1, 2])


def test_causal_history_excludes_more_recent_events_and_handles_empty_feeds():
    torch.manual_seed(31)
    model = Ranker().eval()
    history = torch.zeros((2, L, 2), dtype=torch.long)
    history[:, :, 0] = PAD
    history[0, :7, 0] = torch.arange(7)
    changed = history.clone()
    changed[0, :2, 0] += 20
    with torch.no_grad():
        a, mask_a = model.encode(history)
        b, mask_b = model.encode(changed)
    torch.testing.assert_close(a[:, :-2], b[:, :-2])
    torch.testing.assert_close(mask_a, mask_b)
    assert torch.isfinite(a).all() and not a[1].any()


def test_full_slate_inference_is_candidate_permutation_equivariant():
    torch.manual_seed(2)
    model = Ranker().eval()
    hist = torch.zeros((2, L, 2), dtype=torch.long)
    hist[:, :, 0] = PAD
    hist[0, :4, 0] = torch.arange(4)
    user = torch.randn(2, 128)
    args = (
        torch.randn(2, 5, 128),
        torch.arange(10).view(2, 5),
        torch.ones(2, 5, dtype=torch.long),
        torch.randn(2, 5, 10),
    )
    perm = torch.tensor([4, 2, 1, 3, 0])
    with torch.no_grad():
        base = model.score(hist, user, *args)
        shuffled = model.score(hist, user, *(x[:, perm] for x in args))
    torch.testing.assert_close(base[:, perm], shuffled)


def test_smooth_full_ndcg_ignores_padded_rows_and_approaches_official_ranks():
    from avito.metrics import ndcg_by_group
    from tools.semantic_sequence import full_slate_loss

    score = torch.tensor([[2.0, 0.0, 1.0, 500.0], [1.0, 0.0, 2.0, 3.0]])
    target = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    exact = ndcg_by_group(target[valid].numpy(), score[valid].numpy(), [3, 4], (None,))["ndcg"].mean()
    assert abs(float(-full_slate_loss(score, target, valid, "smooth_ndcg", 0.001)) - exact) < 1e-6
