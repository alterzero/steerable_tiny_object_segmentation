"""Feature-level filtering blocks compared in the kernel ablation (E2).

Every block maps (B, C, H, W) -> (B, C, H, W) as  x + BN(PW(op(x))), so the only thing that
changes between ablation rows is `op`, the way local structure is filtered.

    none          identity (no block)
    conv          two depthwise 3x3 convs              -> capacity control, no adaptivity
    strip         depthwise 1xk + kx1                  -> fixed axis-aligned elongated kernels
    g2_bank       fixed 2nd-derivative bank, 8 angles, max-pooled over angle (no prediction)
    log           per-pixel scale, isotropic LoG       -> "ours" with steering switched off
    iso_gauss     per-pixel isotropic Gaussian smoothing
    aniso_gauss   per-pixel steered anisotropic Gaussian smoothing (LeRF-style kernel)
    dyn_free      per-pixel free-form kxk kernel (involution-style, unconstrained)
    dcn           deformable conv v2 (depthwise)
    dsconv        dynamic snake conv (x and y branches), re-implementation of DSCNet's op
    g2_ridge      OURS: per-pixel steered Gaussian 2nd-derivative (ridge) filter
    g2_ridge+aniso  ours followed by steered anisotropic smoothing along the crack
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pw(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class Residual(nn.Module):
    """x + BN(PW(op(x))). The last BN starts at zero so every block is an identity at init."""

    def __init__(self, op: nn.Module, c: int, op_out: int):
        super().__init__()
        self.op, self.proj = op, _pw(op_out, c)
        nn.init.zeros_(self.proj[1].weight)

    def forward(self, x, guide=None):
        y = self.op(x, guide) if getattr(self.op, "takes_guide", False) else self.op(x)
        return F.relu(x + self.proj(y))


# --------------------------------------------------------------------------- kernel bases
def gaussian_1d(sigma: float, size: int):
    """1-D Gaussian g and its scale-normalised derivatives sigma*g', sigma^2*g'' (zero-sum)."""
    r = size // 2
    x = torch.arange(-r, r + 1.0)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    d1 = -x / sigma ** 2 * g
    d2 = (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * g
    return g, d1 * sigma, d2 * sigma ** 2 - (d2 * sigma ** 2).mean()


def gaussian_2nd_derivatives(sigma: float, size: int) -> torch.Tensor:
    """Scale-normalised Gxx, Gxy, Gyy as dense 2-D kernels, shape (3, size, size). Rows are y, columns x."""
    g, d1, d2 = gaussian_1d(sigma, size)
    return torch.stack([torch.outer(g, d2), torch.outer(d1, d1), torch.outer(d2, g)])


class SeparableG2(nn.Module):
    """Depthwise Gxx, Gxy, Gyy responses for several scales, computed separably.

    Gxx = g(y) d2(x), Gxy = d1(y) d1(x), Gyy = d2(y) g(x), so one horizontal and one vertical
    1-D depthwise pass replace a dense k x k kernel (2k instead of k^2 MACs per output).
    Weights are fixed buffers built for `c` channels, which keeps the op ONNX/TensorRT friendly.
    Output (B, C, S, 3, H, W).
    """

    def __init__(self, c: int, sigmas):
        super().__init__()
        size = 2 * math.ceil(3 * max(sigmas)) + 1
        h, v = [], []
        for sg in sigmas:
            g, d1, d2 = gaussian_1d(sg, size)
            h += [d2, d1, g]           # x-direction factor of Gxx, Gxy, Gyy
            v += [g, d1, d2]           # y-direction factor
        h, v = torch.stack(h), torch.stack(v)                        # (3S, k)
        self.register_buffer("wh", h.repeat(c, 1)[:, None, None, :])  # (C*3S, 1, 1, k)
        self.register_buffer("wv", v.repeat(c, 1)[:, None, :, None])  # (C*3S, 1, k, 1)
        self.c, self.s, self.pad = c, len(sigmas), size // 2

    def forward(self, x):
        b, c, hh, ww = x.shape
        y = F.conv2d(x, self.wh, padding=(0, self.pad), groups=c)
        y = F.conv2d(y, self.wv, padding=(self.pad, 0), groups=c * 3 * self.s)
        return y.view(b, c, self.s, 3, hh, ww)


def steer_g2(rxx, rxy, ryy, c2, s2):
    """Second derivative across (normal) and along (tangent) direction theta.

    theta is the crack direction, given in double-angle form c2 = cos 2theta, s2 = sin 2theta,
    so theta and theta + pi are the same orientation. With n = (-sin, cos):
        n^T H n = (1 - c2)/2 * rxx - s2 * rxy + (1 + c2)/2 * ryy
    """
    normal = 0.5 * (1 - c2) * rxx - s2 * rxy + 0.5 * (1 + c2) * ryy
    tangent = 0.5 * (1 + c2) * rxx + s2 * rxy + 0.5 * (1 - c2) * ryy
    return normal, tangent


# --------------------------------------------------------------------------- parameter heads
class ParamHead(nn.Module):
    """Predicts per-pixel kernel parameters from features, the input image, or both."""

    def __init__(self, c: int, n_out: int, source: str = "feat"):
        super().__init__()
        self.source = source
        cin = {"feat": c, "image": 16, "both": c + 16}[source]
        if source in ("image", "both"):
            self.img = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
                                 nn.BatchNorm2d(cin), nn.ReLU(inplace=True), nn.Conv2d(cin, n_out, 1))

    def forward(self, x, guide=None):
        if self.source == "feat":
            return self.out(x)
        if guide is None:
            raise ValueError(f"param source '{self.source}' needs the input image as guide")
        g = F.interpolate(guide.mean(1, keepdim=True), size=x.shape[-2:], mode="area")
        g = self.img(g)
        return self.out(g if self.source == "image" else torch.cat([x, g], 1))


def orientation(raw: torch.Tensor, mode: str):
    """raw (B, G, 2, H, W) -> (c2, s2). 'double' is continuous; 'direct' regresses theta and wraps at pi."""
    if mode == "double":
        v = F.normalize(raw, dim=2, eps=1e-6)
        return v[:, :, 0], v[:, :, 1]
    if mode == "direct":
        theta = math.pi * torch.sigmoid(raw[:, :, 0])
        return torch.cos(2 * theta), torch.sin(2 * theta)
    raise ValueError(mode)


# --------------------------------------------------------------------------- ours
class SteerableRidge(nn.Module):
    """Per-pixel steered Gaussian 2nd-derivative filtering (the proposed op).

    Three fixed depthwise filters per scale (Gxx, Gxy, Gyy) are combined with a predicted
    orientation into a cross-crack (ridge) and along-crack response; a predicted soft
    choice over scales picks the crack width. Channels share one orientation per group.
    """

    takes_guide = True

    def __init__(self, c, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat", steer=True):
        super().__init__()
        assert c % groups == 0
        self.c, self.g, self.s, self.orient, self.steer = c, groups, len(sigmas), orient, steer
        self.g2 = SeparableG2(c, sigmas)
        n_out = groups * ((2 if steer else 0) + self.s)
        self.head = ParamHead(c, n_out, source)
        self.last_theta = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.g2(x).view(b, self.g, c // self.g, self.s, 3, h, w)
        p = self.head(x, guide).view(b, self.g, -1, h, w)
        scale_w = p[:, :, -self.s:].softmax(2)[:, :, None, :, None]          # (B,G,1,S,1,H,W)
        rxx, rxy, ryy = resp.unbind(4)                                       # (B,G,C/G,S,H,W)
        if self.steer:
            c2, s2 = orientation(p[:, :, :2], self.orient)                   # (B,G,H,W)
            self.last_theta = 0.5 * torch.atan2(s2, c2).detach()
            c2, s2 = c2[:, :, None, None], s2[:, :, None, None]
            normal, tangent = steer_g2(rxx, rxy, ryy, c2, s2)
            out = torch.stack([normal, tangent], 4)                          # (B,G,C/G,S,2,H,W)
        else:
            out = (0.5 * (rxx + ryy)).unsqueeze(4)                           # isotropic LoG
        out = (out * scale_w).sum(3)                                         # (B,G,C/G,K,H,W)
        return out.reshape(b, -1, h, w)


class G2Bank(nn.Module):
    """Fixed bank: 2nd-derivative normal response at 8 angles, max and mean over angle. No prediction."""

    def __init__(self, c, sigma=1.0, n_angles=8):
        super().__init__()
        self.g2 = SeparableG2(c, (sigma,))
        th = torch.arange(n_angles) * math.pi / n_angles
        self.register_buffer("c2", torch.cos(2 * th))
        self.register_buffer("s2", torch.sin(2 * th))

    def forward(self, x):
        b, c, h, w = x.shape
        r = self.g2(x).view(b, c, 3, 1, h, w)
        normal, _ = steer_g2(r[:, :, 0], r[:, :, 1], r[:, :, 2], self.c2[:, None, None], self.s2[:, None, None])
        return torch.cat([normal.amax(2), normal.mean(2)], 1)


# --------------------------------------------------------------------------- per-pixel kernels via unfold
class DynamicKernel(nn.Module):
    """Applies a per-pixel k x k kernel, shared inside channel groups.

    kind='aniso'  LeRF-style steered anisotropic Gaussian (theta, sigma_along, sigma_across)
    kind='iso'    isotropic Gaussian with per-pixel sigma
    kind='free'   unconstrained kernel weights (involution-style)
    """

    takes_guide = True

    def __init__(self, c, kind="aniso", k=7, groups=4, orient="double", source="feat"):
        super().__init__()
        self.c, self.k, self.g, self.kind, self.orient = c, k, groups, kind, orient
        per_group = {"aniso": 4, "iso": 1, "free": k * k}[kind]
        self.head = ParamHead(c, groups * per_group, source)
        r = k // 2
        dy, dx = torch.meshgrid(torch.arange(-r, r + 1.0), torch.arange(-r, r + 1.0), indexing="ij")
        self.register_buffer("dx", dx.reshape(1, 1, -1, 1, 1))
        self.register_buffer("dy", dy.reshape(1, 1, -1, 1, 1))
        self.last_theta = None

    def kernel(self, p):
        b, _, h, w = p.shape
        p = p.view(b, self.g, -1, h, w)
        if self.kind == "free":
            return p
        if self.kind == "iso":
            sig = 0.5 + F.softplus(p[:, :, 0:1])
            logits = -(self.dx ** 2 + self.dy ** 2) / (2 * sig ** 2)
        else:
            c2, s2 = orientation(p[:, :, :2], self.orient)
            theta = 0.5 * torch.atan2(s2, c2)
            self.last_theta = theta.detach()
            ct, st = torch.cos(theta)[:, :, None], torch.sin(theta)[:, :, None]
            sa = 0.5 + F.softplus(p[:, :, 2:3])            # along the crack
            sc = 0.5 + F.softplus(p[:, :, 3:4])            # across the crack
            u = self.dx * ct + self.dy * st
            v = -self.dx * st + self.dy * ct
            logits = -(u ** 2 / (2 * sa ** 2) + v ** 2 / (2 * sc ** 2))
        return logits.softmax(2)                            # normalised weights, sum to 1

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        wgt = self.kernel(self.head(x, guide))                                   # (B,G,k2,H,W)
        # Sum of k^2 shifted copies instead of F.unfold: same result, but never materialises the
        # (B, C, k^2, H, W) tensor (49x the features for k = 7), which dominated training memory.
        r = self.k // 2
        xp = F.pad(x, (r, r, r, r)).view(b, self.g, c // self.g, h + 2 * r, w + 2 * r)
        out = x.new_zeros(b, self.g, c // self.g, h, w)
        for i in range(self.k * self.k):
            dy, dx = divmod(i, self.k)
            out = out + xp[..., dy:dy + h, dx:dx + w] * wgt[:, :, i:i + 1]
        return out.reshape(b, c, h, w)


# --------------------------------------------------------------------------- deformable family
class DeformDW(nn.Module):
    """Depthwise deformable conv v2 (torchvision op)."""

    def __init__(self, c, k=3):
        super().__init__()
        from torchvision.ops import DeformConv2d
        self.offset = nn.Conv2d(c, 3 * k * k, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.conv = DeformConv2d(c, c, k, padding=k // 2, groups=c, bias=False)
        self.kk = k * k

    def forward(self, x):
        o = self.offset(x)
        return self.conv(x, o[:, :2 * self.kk], torch.sigmoid(o[:, 2 * self.kk:]))


class DSConv(nn.Module):
    """Dynamic snake convolution, x- and y-axis branches.

    Re-implementation of the operator in DSCNet (Qi et al., ICCV 2023): offsets across the
    kernel axis are accumulated outward from the centre, so the sampling path stays connected
    like a snake. Check numbers against the official code before reporting it as DSCNet.
    """

    def __init__(self, c, k=9, extend=1.0):
        super().__init__()
        self.k, self.extend = k, extend
        self.offset = nn.Sequential(nn.Conv2d(c, 2 * k, 3, padding=1), nn.BatchNorm2d(2 * k))
        self.conv_x = nn.Conv2d(c, c, (1, k), stride=(1, k), groups=c, bias=False)
        self.conv_y = nn.Conv2d(c, c, (1, k), stride=(1, k), groups=c, bias=False)

    def _cumulative(self, off):
        """off (B,K,H,W) in [-1,1] -> displacement with centre 0 and outward cumulative sums."""
        c = self.k // 2
        right = torch.cumsum(off[:, c + 1:], 1)
        left = torch.cumsum(off[:, :c].flip(1), 1).flip(1)
        return torch.cat([left, torch.zeros_like(off[:, c:c + 1]), right], 1) * self.extend

    def _sample(self, x, along_x: bool, disp):
        b, c, h, w = x.shape
        ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                                torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
        steps = torch.arange(self.k, device=x.device, dtype=x.dtype) - self.k // 2
        if along_x:
            px = xs[None, None] + steps[None, :, None, None]
            py = ys[None, None] + disp
        else:
            py = ys[None, None] + steps[None, :, None, None]
            px = xs[None, None] + disp
        px, py = torch.broadcast_tensors(px, py)
        grid = torch.stack([2 * px / max(w - 1, 1) - 1, 2 * py / max(h - 1, 1) - 1], -1)  # (B,K,H,W,2)
        grid = grid.permute(0, 2, 3, 1, 4).reshape(b, h, w * self.k, 2)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    def forward(self, x):
        off = torch.tanh(self.offset(x))
        dx = self._cumulative(off[:, :self.k])
        dy = self._cumulative(off[:, self.k:])
        out_x = self.conv_x(self._sample(x, True, dy))
        out_y = self.conv_y(self._sample(x, False, dx))
        return torch.cat([out_x, out_y], 1)


# --------------------------------------------------------------------------- simple controls
class DWConv(nn.Module):
    def __init__(self, c, k=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=False), nn.BatchNorm2d(c),
                                 nn.ReLU(inplace=True), nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=False))

    def forward(self, x):
        return self.net(x)


class StripDW(nn.Module):
    def __init__(self, c, k=9):
        super().__init__()
        self.h = nn.Conv2d(c, c, (1, k), padding=(0, k // 2), groups=c, bias=False)
        self.v = nn.Conv2d(c, c, (k, 1), padding=(k // 2, 0), groups=c, bias=False)

    def forward(self, x):
        return torch.cat([self.h(x), self.v(x)], 1)


class Sequential2(nn.Module):
    takes_guide = True

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x, guide=None):
        return self.b(self.a(x, guide), guide)


# --------------------------------------------------------------------------- factory
def make_block(kind: str, c: int, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat", k=7):
    if kind == "none":
        return None
    if kind == "conv":
        return Residual(DWConv(c), c, c)
    if kind == "strip":
        return Residual(StripDW(c), c, 2 * c)
    if kind == "g2_bank":
        return Residual(G2Bank(c, sigma=sigmas[0]), c, 2 * c)
    if kind == "log":
        return Residual(SteerableRidge(c, sigmas, groups, orient, source, steer=False), c, c)
    if kind == "g2_ridge":
        return Residual(SteerableRidge(c, sigmas, groups, orient, source), c, 2 * c)
    if kind in ("aniso_gauss", "iso_gauss", "dyn_free"):
        sub = {"aniso_gauss": "aniso", "iso_gauss": "iso", "dyn_free": "free"}[kind]
        return Residual(DynamicKernel(c, sub, k, groups, orient, source), c, c)
    if kind == "g2_ridge+aniso":
        op = Sequential2(SteerableRidge(c, sigmas, groups, orient, source),
                         DynamicKernel(2 * c, "aniso", k, groups, orient, source="feat"))
        return Residual(op, c, 2 * c)
    if kind == "dcn":
        return Residual(DeformDW(c), c, c)
    if kind == "dsconv":
        return Residual(DSConv(c), c, 2 * c)
    raise ValueError(f"unknown block kind: {kind}")


BLOCK_KINDS = ["none", "conv", "strip", "g2_bank", "log", "iso_gauss", "aniso_gauss", "dyn_free",
               "dcn", "dsconv", "g2_ridge", "g2_ridge+aniso"]
