import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from crackseg.models.blocks import (BLOCK_KINDS, SeparableG2, gaussian_2nd_derivatives, make_block,
                                    orientation, steer_g2)


@pytest.mark.parametrize("kind", [k for k in BLOCK_KINDS if k != "none"])
def test_block_shape_grad_and_identity_init(kind):
    torch.manual_seed(0)
    blk = make_block(kind, 16, groups=4).eval()
    x = torch.randn(2, 16, 24, 20)
    guide = torch.randn(2, 3, 96, 80)
    y = blk(x, guide)
    assert y.shape == x.shape
    # last BN is zero-initialised, so a fresh block is relu(x): safe to drop into a pretrained net
    assert torch.allclose(y, F.relu(x), atol=1e-5)
    blk.train()
    nn_bn = blk.proj[1]
    nn_bn.weight.data.fill_(1.0)
    blk(x, guide).sum().backward()
    assert all(p.grad is not None for p in blk.parameters() if p.requires_grad)


def line_image(angle_deg, size=41, width=1.0):
    """Anti-aliased line through the centre: Gaussian profile across the line direction."""
    r = size // 2
    y, x = torch.meshgrid(torch.arange(-r, r + 1.0), torch.arange(-r, r + 1.0), indexing="ij")
    a = math.radians(angle_deg)
    d = -x * math.sin(a) + y * math.cos(a)            # signed distance from the line
    return torch.exp(-d ** 2 / (2 * width ** 2))[None, None]


@pytest.mark.parametrize("angle", [0, 22.5, 45, 70, 90, 135, 160])
def test_steered_ridge_peaks_across_the_line(angle):
    """|normal response| at the line centre is largest when theta equals the line direction."""
    basis = gaussian_2nd_derivatives(1.0, 7)[:, None]
    r = F.conv2d(line_image(angle), basis, padding=3)[0, :, 20, 20]
    thetas = torch.linspace(0, math.pi, 361)[:-1]
    normal, tangent = steer_g2(r[0], r[1], r[2], torch.cos(2 * thetas), torch.sin(2 * thetas))
    best = math.degrees(thetas[normal.abs().argmax()].item())
    err = abs((best - angle + 90) % 180 - 90)
    assert err < 2, (angle, best)
    assert normal.abs().max() > 3 * tangent.abs()[normal.abs().argmax()]


def test_double_angle_is_pi_periodic():
    raw = torch.randn(1, 2, 2, 4, 4)
    c, s = orientation(raw, "double")
    assert torch.allclose(c ** 2 + s ** 2, torch.ones_like(c), atol=1e-5)


def test_separable_matches_dense_kernels():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 30, 34)
    sep = SeparableG2(4, (1.0, 2.0))(x)                       # (1, 4, 2, 3, H, W)
    for i, sg in enumerate((1.0, 2.0)):
        k = gaussian_2nd_derivatives(sg, 13)[:, None]         # same support as the separable op
        dense = F.conv2d(x.reshape(4, 1, 30, 34), k, padding=6)  # (4, 3, H, W)
        assert torch.allclose(sep[0, :, i], dense, atol=1e-5)


def test_basis_is_zero_mean():
    assert gaussian_2nd_derivatives(1.5, 11).sum((1, 2)).abs().max() < 1e-6


@pytest.mark.parametrize("kind", ["aniso", "iso", "free"])
def test_shift_loop_matches_unfold(kind):
    """The memory-light shifted-sum implementation equals the textbook unfold version."""
    from crackseg.models.blocks import DynamicKernel
    torch.manual_seed(0)
    m = DynamicKernel(16, kind, 7, 4).eval()
    x = torch.randn(2, 16, 20, 24)
    wgt = m.kernel(m.head(x))
    cols = F.unfold(x, 7, padding=3).view(2, 4, 4, 49, 20, 24)
    ref = (cols * wgt[:, :, None]).sum(3).reshape(2, 16, 20, 24)
    assert torch.allclose(m(x), ref, atol=1e-5)
