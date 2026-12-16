from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from avito.next_event_pilot import (  # noqa: E402
    HistorySampler,
    NextEventHead,
    adapt_parameters,
    contrastive_loss,
    encode_history,
    transition_indices,
)
from avito.seqrank import SeqRanker  # noqa: E402


def test_transition_uses_only_older_distinct_events():
    items = np.array([8, 8, 7, 7, 6, 5, 5, 4])
    target, context = transition_indices(items, 1, 3)
    assert target == 3  # first event of the target's burst in chronological order
    np.testing.assert_array_equal(context, [4, 5, 7])
    assert (context > target).all()
    np.testing.assert_array_equal(items[context], [6, 5, 4])


def test_sampler_excludes_target_and_future_events_from_context():
    n = 128
    split = SimpleNamespace(h=np.array([n]), ho=np.array([0, n]), heidx=np.arange(n),
                            hcat=np.zeros(n, np.int64), htype=np.zeros(n, np.int64), hsrc=np.zeros(n, np.int64),
                            emb=np.repeat(np.arange(n, dtype=np.int8)[:, None], 128, axis=1))
    sampler = HistorySampler(split, np.arange(n), seed=83, batch_size=4, context_length=16)
    batch = sampler.batch()
    for i in range(4):
        length = int(batch["h"][i])
        assert (batch["he"][i, :length, 0] > batch["target_emb"][i, 0]).all()
    assert len(sampler.seen) == 4


def test_duplicate_targets_are_not_false_negatives():
    target = torch.tensor([[1.0, 0], [1.0, 0]])
    loss = contrastive_loss(target, target, torch.tensor([7, 7]))
    assert float(loss) == pytest.approx(0.0)


def test_history_pretraining_updates_history_only_and_ignores_padding():
    model = SeqRanker(d=16, heads=2, set_layers=1, hist_layers=1, dropout=0)
    adapt_parameters(model)
    head = NextEventHead(16)
    b = {"he": torch.randn(3, 5, 128), "hcat": torch.zeros(3, 5, dtype=torch.long),
         "htype": torch.zeros(3, 5, dtype=torch.long), "hsrc": torch.zeros(3, 5, dtype=torch.long),
         "hmiss": torch.zeros(3, 5), "h": torch.tensor([2, 3, 4]), "target_emb": torch.randn(3, 128),
         "target_item": torch.arange(3), "target_type": torch.zeros(3, dtype=torch.long),
         "target_source": torch.zeros(3, dtype=torch.long)}
    expected = encode_history(model, b)
    changed = {k: v.clone() for k, v in b.items()}
    for i, length in enumerate(b["h"]):
        changed["he"][i, int(length):] = 100
    torch.testing.assert_close(expected, encode_history(model, changed))
    head(expected, b).backward()
    assert any(p.grad is not None for p in model.hist_blocks.parameters())
    assert all(p.grad is None for p in model.item.parameters())
    assert all(p.grad is None for p in model.head.parameters())
