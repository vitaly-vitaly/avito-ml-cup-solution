import pytest

torch = pytest.importorskip("torch")

from avito.dual_head_pilot import ProductionHead, bounded_predict, position_features  # noqa: E402


def test_padded_positions_do_not_change_valid_privileged_features():
    position = torch.tensor([[2.0, 9.0, 0.0]])
    pad = torch.tensor([[False, False, True]])
    first = position_features(position, pad, torch.tensor([2]))
    position[0, 2] = 1e6
    second = position_features(position, pad, torch.tensor([2]))
    torch.testing.assert_close(first[:, :2], second[:, :2])


def test_production_loss_updates_shared_features_without_updating_serving_head():
    serving = torch.nn.Sequential(torch.nn.LayerNorm(4), torch.nn.Linear(4, 1))
    production = ProductionHead(serving, 4)
    hidden = torch.randn(1, 2, 4, requires_grad=True)
    logits = production(hidden, torch.tensor([[1.0, 2.0]]), torch.zeros(1, 2, dtype=torch.bool), torch.tensor([2]))
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([[1.0, 0.0]])).backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert all(p.grad is None for p in serving.parameters())
    assert production.head[-1].weight.grad is not None


def test_bounded_prediction_scatter_preserves_flat_candidate_order():
    import numpy as np

    class Split:
        m = np.array([3, 7, 2])
        co = np.array([0, 3, 10, 12])

        def batch(self, feeds, max_hist):
            sizes = self.m[feeds]
            values = np.zeros((len(feeds), int(sizes.max())), np.float32)
            for row, feed in enumerate(feeds):
                values[row, :self.m[feed]] = np.arange(self.co[feed], self.co[feed + 1]) + 1
            return {"values": torch.from_numpy(values), "m": torch.from_numpy(sizes)}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

        def forward(self, batch):
            assert len(batch["m"]) == 1
            return batch["values"] + self.offset, torch.arange(batch["values"].shape[1])[None] >= batch["m"][:, None]

    values = bounded_predict(Model(), Split(), np.array([2, 0]), 100, 0, 32, 1)
    np.testing.assert_array_equal(values, [1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 11, 12])
