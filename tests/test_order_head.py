import numpy as np
import torch

from tools.refit_order_head import fisher


def test_head_moments_match_autograd_listwise_objective_with_padding():
    h = torch.tensor([[[1.0, 0.5], [0.0, -1.0], [9.0, 9.0]], [[1.0, -2.0], [2.0, 0.3], [0.8, 1.0]]])
    b = torch.tensor([[3.0, 2.0, 50.0], [-2.0, 0.5, 1.0]])
    mask = torch.tensor([[False, False, True], [False, False, False]])
    y = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    g, c = fisher(h, b, mask, y)
    w = torch.zeros(2, requires_grad=True)

    def loss(v):
        logp = (b + h @ v).masked_fill(mask, -10000).log_softmax(1)
        return -(logp * y).sum(1) @ torch.tensor([1.0, 1 / (1 + 1 / np.log2(3))], dtype=torch.float32)

    gg = torch.autograd.grad(loss(w), w)[0]
    hh = torch.autograd.functional.hessian(loss, w)
    np.testing.assert_allclose(g, -gg.numpy(), atol=1e-6)
    np.testing.assert_allclose(c, hh.numpy(), atol=1e-6)
