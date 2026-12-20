import torch

from ..e1_handoff.reference import arm_weights
from .pilot import ARMS, edit


def test_reference():
    torch.manual_seed(19)
    masks = torch.zeros(5, 4, 1, 1, 10, dtype=torch.bool)
    spans = [[0, 1], [2, 3], [4], [5]]
    for i, p in enumerate(spans):
        masks[:, i, :, :, p] = True
    codes = torch.arange(5)[:, None, None, None]
    weights = torch.rand(5, 8, 4, 10)
    weights[4, 0, 0, 5] = 0
    weights /= weights.sum(-1, keepdim=True)
    v = torch.eye(10).expand(5, 8, 10, 10)
    dv, err = edit(weights, v, masks, codes)
    assert err.max() < 1e-6
    for i, arm in enumerate(ARMS[1:], start=1):
        expected, _ = arm_weights(weights[i].reshape(32, 10), torch.ones(10, dtype=torch.bool), spans, 0, arm)
        torch.testing.assert_close((weights + dv)[i].reshape(32, 10), expected)
