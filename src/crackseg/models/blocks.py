"""Feature-level filtering blocks compared in the kernel ablation (E2) and G-family expansion (E13).

Every block maps (B, C, H, W) -> (B, C, H, W) as  x + BN(PW(op(x))), so the only thing that
changes between ablation rows is `op`, the way local structure is filtered.

    none            identity (no block)
    conv            two depthwise 3x3 convs              -> capacity control, no adaptivity
    strip           depthwise 1xk + kx1                  -> fixed axis-aligned elongated kernels
    g2_bank         fixed 2nd-derivative bank, 8 angles, max-pooled over angle (no prediction)
    log             per-pixel scale, isotropic LoG       -> "ours" with steering switched off
    iso_gauss       per-pixel isotropic Gaussian smoothing
    aniso_gauss     per-pixel steered anisotropic Gaussian smoothing (LeRF-style kernel)
    dyn_free        per-pixel free-form kxk kernel (involution-style, unconstrained)
    dcn             deformable conv v2 (depthwise)
    dsconv          dynamic snake conv (x and y branches), re-implementation of DSCNet's op
    g2_ridge        OURS: per-pixel steered Gaussian 2nd-derivative (ridge) filter
    g2_ridge+aniso  ours followed by steered anisotropic smoothing along the crack
    g2_aniso_fast   ours with shared-theta separable steerable tangent smoothing (O(2k), ONNX-friendly)
    g_jet           steerable Gaussian 2-Jet (G0 + G1 + G2) with phase-invariant quadrature energy
    g2_g4           Canny-optimal higher-order steerable ridge (G2 + G4, Jacob & Unser TPAMI 2004)
    g2_eigen        analytical Hessian principal-curvature & junction invariants (Lindeberg / Frangi)
    g2_lerf         corrected separable LeRF-Ridge-Jet (non-negative unit-sum anisotropic tangent + sign-corrected ridge + quadrature energy)
    aniso_lerf      exact LeRF-PyTorch kxk anisotropic Gaussian (atan2-free double-angle quadratic form + direct inverse scales)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pw(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class Residual(nn.Module):
    """x + BN(PW(op(x))). The last BN starts at zero (or init_gamma) so every block is an identity at init."""

    def __init__(self, op: nn.Module, c: int, op_out: int, init_gamma: float = 0.0, post_relu: bool = True):
        super().__init__()
        self.op, self.proj = op, _pw(op_out, c)
        self.post_relu = post_relu
        nn.init.constant_(self.proj[1].weight, init_gamma)

    def forward(self, x, guide=None):
        y = self.op(x, guide) if getattr(self.op, "takes_guide", False) else self.op(x)
        out = x + self.proj(y)
        return F.relu(out) if self.post_relu else out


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


def gaussian_1d_up_to_4(sigma: float, size: int):
    """1-D Gaussian g and scale-normalised derivatives up to 4th order (g, d1, d2, d3, d4)."""
    r = size // 2
    x = torch.arange(-r, r + 1.0)
    z = x / sigma
    g = torch.exp(-0.5 * z ** 2)
    g = g / g.sum()
    d1 = -z * g
    d2 = (z ** 2 - 1.0) * g
    d2 = d2 - d2.mean()
    d3 = -(z ** 3 - 3.0 * z) * g
    d4 = ((z ** 4 - 6.0 * z ** 2 + 3.0) / 3.0) * g
    d4 = d4 - d4.mean()
    return g, d1, d2, d3, d4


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


class SeparableJet(nn.Module):
    """Depthwise 2-Jet responses (G0, Gx, Gy, Gxx, Gxy, Gyy) across scales, computed separably.

    Output shape: (B, C, S, 6, H, W) at O(2k) MACs per basis response.
    """

    def __init__(self, c: int, sigmas):
        super().__init__()
        size = 2 * math.ceil(3 * max(sigmas)) + 1
        h, v = [], []
        for sg in sigmas:
            g, d1, d2 = gaussian_1d(sg, size)
            # 6 basis terms: G0=g(y)g(x), Gx=g(y)d1(x), Gy=d1(y)g(x), Gxx=g(y)d2(x), Gxy=d1(y)d1(x), Gyy=d2(y)g(x)
            h += [g, d1, g, d2, d1, g]
            v += [g, g, d1, g, d1, d2]
        h, v = torch.stack(h), torch.stack(v)                        # (6S, k)
        self.register_buffer("wh", h.repeat(c, 1)[:, None, None, :])
        self.register_buffer("wv", v.repeat(c, 1)[:, None, :, None])
        self.c, self.s, self.pad = c, len(sigmas), size // 2

    def forward(self, x):
        b, c, hh, ww = x.shape
        y = F.conv2d(x, self.wh, padding=(0, self.pad), groups=c)
        y = F.conv2d(y, self.wv, padding=(self.pad, 0), groups=c * 6 * self.s)
        return y.view(b, c, self.s, 6, hh, ww)


class SeparableG2G4(nn.Module):
    """Depthwise G2 (3 bases) + G4 (5 bases) responses across scales, computed separably.

    Output shape: (B, C, S, 8, H, W) where indices 0..2 are (Gxx, Gxy, Gyy) and
    indices 3..7 are (Gxxxx, Gxxxy, Gxxyy, Gxyyy, Gyyyy).
    """

    def __init__(self, c: int, sigmas):
        super().__init__()
        size = 2 * math.ceil(3.5 * max(sigmas)) + 1
        h, v = [], []
        for sg in sigmas:
            g, d1, d2, d3, d4 = gaussian_1d_up_to_4(sg, size)
            h += [d2, d1, g, d4, d3, d2, d1, g]
            v += [g, d1, d2, g, d1, d2, d3, d4]
        h, v = torch.stack(h), torch.stack(v)                        # (8S, k)
        self.register_buffer("wh", h.repeat(c, 1)[:, None, None, :])
        self.register_buffer("wv", v.repeat(c, 1)[:, None, :, None])
        self.c, self.s, self.pad = c, len(sigmas), size // 2

    def forward(self, x):
        b, c, hh, ww = x.shape
        y = F.conv2d(x, self.wh, padding=(0, self.pad), groups=c)
        y = F.conv2d(y, self.wv, padding=(self.pad, 0), groups=c * 8 * self.s)
        return y.view(b, c, self.s, 8, hh, ww)


def steer_g2(rxx, rxy, ryy, c2, s2):
    """Second derivative across (normal) and along (tangent) direction theta.

    theta is the crack direction, given in double-angle form c2 = cos 2theta, s2 = sin 2theta,
    so theta and theta + pi are the same orientation. With n = (-sin, cos):
        n^T H n = (1 - c2)/2 * rxx - s2 * rxy + (1 + c2)/2 * ryy
    """
    normal = 0.5 * (1 - c2) * rxx - s2 * rxy + 0.5 * (1 + c2) * ryy
    tangent = 0.5 * (1 + c2) * rxx + s2 * rxy + 0.5 * (1 - c2) * ryy
    return normal, tangent


def steer_g4(r40, r31, r22, r13, r04, c2, s2):
    """Fourth derivative across (normal) and along (tangent) direction theta from (c2, s2).

    Uses quadruple-angle identities c4 = c2^2 - s2^2, s4 = 2*c2*s2, requiring zero extra
    parameters from ParamHead while narrowing angular beamwidth from 90 deg to 55 deg.
    """
    c4 = c2 * c2 - s2 * s2
    s4 = 2.0 * c2 * s2
    w40_n = 0.125 * (3.0 - 4.0 * c2 + c4)
    w31_n = -(s2 - 0.5 * s4)
    w22_n = 0.75 * (1.0 - c4)
    w13_n = -(s2 + 0.5 * s4)
    w04_n = 0.125 * (3.0 + 4.0 * c2 + c4)
    normal4 = w40_n * r40 + w31_n * r31 + w22_n * r22 + w13_n * r13 + w04_n * r04

    w40_t = 0.125 * (3.0 + 4.0 * c2 + c4)
    w31_t = s2 + 0.5 * s4
    w13_t = s2 - 0.5 * s4
    w04_t = 0.125 * (3.0 - 4.0 * c2 + c4)
    tangent4 = w40_t * r40 + w31_t * r31 + w22_n * r22 + w13_t * r13 + w04_t * r04
    return normal4, tangent4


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


# --------------------------------------------------------------------------- ours (G-family)
class SteerableRidge(nn.Module):
    """Per-pixel steered Gaussian 2nd-derivative filtering (the proposed G2-Ridge op).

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
        self.last_c2s2 = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.g2(x).view(b, self.g, c // self.g, self.s, 3, h, w)
        p = self.head(x, guide).view(b, self.g, -1, h, w)
        scale_w = p[:, :, -self.s:].softmax(2)[:, :, None, :, None]          # (B,G,1,S,1,H,W)
        rxx, rxy, ryy = resp.unbind(4)                                       # (B,G,C/G,S,H,W)
        if self.steer:
            c2, s2 = orientation(p[:, :, :2], self.orient)                   # (B,G,H,W)
            self.last_c2s2 = (c2, s2)
            self.last_theta = 0.5 * torch.atan2(s2, c2).detach()
            c2, s2 = c2[:, :, None, None], s2[:, :, None, None]
            normal, tangent = steer_g2(rxx, rxy, ryy, c2, s2)
            out = torch.stack([normal, tangent], 4)                          # (B,G,C/G,S,2,H,W)
        else:
            self.last_c2s2 = None
            out = (0.5 * (rxx + ryy)).unsqueeze(4)                           # isotropic LoG
        out = (out * scale_w).sum(3)                                         # (B,G,C/G,K,H,W)
        return out.reshape(b, -1, h, w)


class SteerableJet(nn.Module):
    """Steerable Gaussian 2-Jet (G0 + G1 + G2) with phase-invariant quadrature local energy (`g_jet`).

    Unifies three complementary properties in one separable O(2k) pass:
      1. G0 isotropic smoothing (denoises background grain around thin 1-2 px cracks)
      2. G2 normal & tangent ridge filtering (even-symmetric valley detector)
      3. Phase-invariant G1+G2 cross-crack quadrature energy sqrt((R2_norm)^2 + (R1_norm)^2),
         where (R1_norm)^2 = steer_g2(Rx^2, Rx*Ry, Ry^2, c2, s2) is strictly pi-periodic and
         captures asymmetric shadow step-edges and wide-crack boundaries missed by pure G2.
    """

    takes_guide = True

    def __init__(self, c, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat"):
        super().__init__()
        assert c % groups == 0
        self.c, self.g, self.s, self.orient = c, groups, len(sigmas), orient
        self.jet = SeparableJet(c, sigmas)
        self.head = ParamHead(c, groups * (2 + self.s), source)
        self.last_theta = None
        self.last_c2s2 = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.jet(x).view(b, self.g, c // self.g, self.s, 6, h, w)
        p = self.head(x, guide).view(b, self.g, -1, h, w)
        scale_w = p[:, :, -self.s:].softmax(2)[:, :, None, :, None]          # (B,G,1,S,1,H,W)
        r0, rx, ry, rxx, rxy, ryy = resp.unbind(4)                           # (B,G,C/G,S,H,W)
        c2, s2 = orientation(p[:, :, :2], self.orient)                       # (B,G,H,W)
        self.last_c2s2 = (c2, s2)
        self.last_theta = 0.5 * torch.atan2(s2, c2).detach()
        c2_4d, s2_4d = c2[:, :, None, None], s2[:, :, None, None]

        r2_norm, r2_tang = steer_g2(rxx, rxy, ryy, c2_4d, s2_4d)
        # Squared normal 1st-derivative (R1_norm)^2 via double-angle identity (pi-periodic!)
        r1_norm_sq, _ = steer_g2(rx * rx, rx * ry, ry * ry, c2_4d, s2_4d)
        quad_energy = torch.sqrt(r2_norm * r2_norm + F.relu(r1_norm_sq) + 1e-6)

        out = torch.stack([r0, r2_norm, r2_tang, quad_energy], 4)            # (B,G,C/G,S,4,H,W)
        out = (out * scale_w).sum(3)                                         # (B,G,C/G,4,H,W)
        return out.reshape(b, 4 * c, h, w)


class SteerableG2G4(nn.Module):
    """Canny-optimal higher-order steerable ridge filter (`g2_g4`, Jacob & Unser, TPAMI 2004).

    Combines 2nd-order (G2) and 4th-order (G4) separable Gaussian derivatives steered by (c2, s2)
    and quadruple-angle harmonics (c4, s4) = (c2^2 - s2^2, 2*c2*s2). Narrows angular selectivity
    from 90 deg (cos^2) to 55 deg (cos^4) to resolve dense branching cracks and Y-junctions.
    """

    takes_guide = True

    def __init__(self, c, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat"):
        super().__init__()
        assert c % groups == 0
        self.c, self.g, self.s, self.orient = c, groups, len(sigmas), orient
        self.basis = SeparableG2G4(c, sigmas)
        self.head = ParamHead(c, groups * (2 + self.s), source)
        self.last_theta = None
        self.last_c2s2 = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.basis(x).view(b, self.g, c // self.g, self.s, 8, h, w)
        p = self.head(x, guide).view(b, self.g, -1, h, w)
        scale_w = p[:, :, -self.s:].softmax(2)[:, :, None, :, None]          # (B,G,1,S,1,H,W)
        rxx, rxy, ryy, r40, r31, r22, r13, r04 = resp.unbind(4)
        c2, s2 = orientation(p[:, :, :2], self.orient)
        self.last_c2s2 = (c2, s2)
        self.last_theta = 0.5 * torch.atan2(s2, c2).detach()
        c2_4d, s2_4d = c2[:, :, None, None], s2[:, :, None, None]

        r2_norm, r2_tang = steer_g2(rxx, rxy, ryy, c2_4d, s2_4d)
        r4_norm, r4_tang = steer_g4(r40, r31, r22, r13, r04, c2_4d, s2_4d)
        out = torch.stack([r2_norm, r4_norm, r2_tang, r4_tang], 4)           # (B,G,C/G,S,4,H,W)
        out = (out * scale_w).sum(3)
        return out.reshape(b, 4 * c, h, w)


class HessianEigenRidge(nn.Module):
    """Closed-form analytical Hessian principal curvatures & junction invariants (`g2_eigen`).

    Diagonalises the 2x2 G2 Hessian matrix [Rxx, Rxy; Rxy, Ryy] analytically at every pixel:
      - Trace (isotropic Laplacian): T = 0.5 * (Rxx + Ryy)
      - Deviatoric anisotropy (maximal ridge strength): D = 0.5 * sqrt((Rxx - Ryy)^2 + 4*Rxy^2)
      - Principal curvatures: lambda_1 = T + D (exact max normal curvature), lambda_2 = T - D (tangent)
      - Signed root-determinant (junction / crack-tip curvature): sign(det H) * sqrt(|det H|)
    Requires zero orientation prediction parameters while exposing analytical principal angles.
    """

    takes_guide = True

    def __init__(self, c, sigmas=(1.0, 2.0), groups=4, source="feat"):
        super().__init__()
        assert c % groups == 0
        self.c, self.g, self.s = c, groups, len(sigmas)
        self.g2 = SeparableG2(c, sigmas)
        self.head = ParamHead(c, groups * self.s, source)
        self.last_theta = None
        self.last_c2s2 = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.g2(x).view(b, self.g, c // self.g, self.s, 3, h, w)
        scale_w = self.head(x, guide).view(b, self.g, self.s, h, w).softmax(2)[:, :, None, :, None]
        rxx, rxy, ryy = resp.unbind(4)                                       # (B,G,C/G,S,H,W)

        tr = 0.5 * (rxx + ryy)
        diff = 0.5 * (rxx - ryy)
        dev = torch.sqrt(diff * diff + rxy * rxy + 1e-6)
        lam_max = tr + dev
        lam_min = tr - dev
        det = rxx * ryy - rxy * rxy
        junction = torch.sign(det) * torch.sqrt(torch.abs(det) + 1e-6)

        # Analytical principal crack tangent double-angle (averaged across group channels & scales)
        c2_star = (-diff / (dev + 1e-6)).mean((2, 3))
        s2_star = (-rxy / (dev + 1e-6)).mean((2, 3))
        self.last_theta = 0.5 * torch.atan2(s2_star, c2_star).detach()

        out = torch.stack([lam_max, lam_min, dev, junction], 4)              # (B,G,C/G,S,4,H,W)
        out = (out * scale_w).sum(3)
        return out.reshape(b, 4 * c, h, w)


class SteerableRidgeAniso(nn.Module):
    """Shared-theta steerable G2 ridge + separable steerable tangent smoothing (O(2k) MACs, ONNX-safe).

    Resolves two bottlenecks of `g2_ridge+aniso`:
    1. Shares the orientation (c2, s2) predicted by a single ParamHead on `x` instead of re-estimating
       orientation from zero-mean 2nd-derivative outputs.
    2. Replaces the 49-step spatial shift loop of DynamicKernel('aniso') with a 1-D separable isotropic
       Gaussian G0 plus steerable tangential 2nd-derivative diffusion (G0 + alpha * d_tt^2 G0) along
       the crack tangent at O(2k) cost.
    """

    takes_guide = True

    def __init__(self, c, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat", sigma_tan=1.5):
        super().__init__()
        assert c % groups == 0
        self.c, self.g, self.s, self.orient = c, groups, len(sigmas), orient
        self.g2 = SeparableG2(c, sigmas)
        self.head = ParamHead(c, groups * (2 + self.s), source)
        # Separable 1-D Gaussian G0 + G2 basis for along-crack tangent smoothing on normal ridge responses
        size = 2 * math.ceil(3 * sigma_tan) + 1
        g0, _, _ = gaussian_1d(sigma_tan, size)
        self.pad_t = size // 2
        self.register_buffer("g0_h", g0.repeat(c, 1)[:, None, None, :])
        self.register_buffer("g0_v", g0.repeat(c, 1)[:, None, :, None])
        self.tan_g2 = SeparableG2(c, (sigma_tan,))
        self.alpha = nn.Parameter(torch.zeros(1, groups, c // groups, 1, 1))
        self.last_theta = None
        self.last_c2s2 = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.g2(x).view(b, self.g, c // self.g, self.s, 3, h, w)
        p = self.head(x, guide).view(b, self.g, -1, h, w)
        scale_w = p[:, :, -self.s:].softmax(2)[:, :, None, :]                # (B,G,1,S,H,W)
        rxx, rxy, ryy = resp.unbind(4)                                       # (B,G,C/G,S,H,W)
        c2, s2 = orientation(p[:, :, :2], self.orient)                       # (B,G,H,W)
        self.last_c2s2 = (c2, s2)
        self.last_theta = 0.5 * torch.atan2(s2, c2).detach()
        c2_4d, s2_4d = c2[:, :, None, None], s2[:, :, None, None]
        normal, tangent = steer_g2(rxx, rxy, ryy, c2_4d, s2_4d)
        r_norm = (normal * scale_w).sum(3)                                   # (B,G,C/G,H,W)
        r_tang = (tangent * scale_w).sum(3)                                  # (B,G,C/G,H,W)

        # Separable tangent smoothing of cross-crack ridge response along shared (c2, s2)
        rn_flat = r_norm.reshape(b, c, h, w)
        g0_rn = F.conv2d(F.conv2d(rn_flat, self.g0_h, padding=(0, self.pad_t), groups=c),
                         self.g0_v, padding=(self.pad_t, 0), groups=c).view(b, self.g, c // self.g, h, w)
        t_resp = self.tan_g2(rn_flat).view(b, self.g, c // self.g, 3, h, w)
        txx, txy, tyy = t_resp.unbind(3)
        c2_3d, s2_3d = c2[:, :, None], s2[:, :, None]
        _, d2_tangent = steer_g2(txx, txy, tyy, c2_3d, s2_3d)
        r_norm_smooth = g0_rn + F.softplus(self.alpha) * d2_tangent
        return torch.cat([r_norm_smooth.reshape(b, c, h, w), r_tang.reshape(b, c, h, w)], dim=1)


class SteerableLeRF(nn.Module):
    """Corrected Separable LeRF-Ridge-Jet (`g2_lerf`): O(2k) separable, ONNX-exportable.

    Fixes the mathematical flaws identified when comparing `g2_ridge` / `g2_aniso_fast` against LeRF-PyTorch:
    1. True Anisotropy without Negative Center-Tap Cancellation:
       Uses the exact non-negative second-moment identity along the tangent u = x*cos(theta) + y*sin(theta):
           (u^2 / sigma^2) * G0 = G0 + d_tt^2 G0 >= 0  everywhere in (x, y).
       Thus, for beta_t = 0.5 * sigmoid(p_aniso) in (0, 0.5), the filter
           K_aniso = G0 + beta_t * d_tt^2 G0
       is strictly non-negative everywhere, has exact unit DC integral (1.0), and elongates the variance
       along the crack tangent to sigma_along^2 = (1 + 2*beta_t) * sigma_across^2 without a 49-step loop.
    2. Zero-Cost Feature-Level LeRF Smoothing:
       Computes R_LeRF = R0 + beta_t * R2_tang directly from the SeparableJet basis responses.
    3. Sign-Corrected Cross-Crack Ridge + Non-Negative Tangential Smoothing:
       Because d2(0) = -g(0) < 0, negates R_ridge = -R2_norm (positive at crack ridges) and smooths it
       along the shared tangent (c2, s2) using the non-negative operator G0 + beta_t * d_tt^2 G0.
    4. Phase-Invariant Quadrature Local Energy:
       Includes E_norm = sqrt((R2_norm)^2 + ReLU((R1_norm)^2)) to capture asymmetric shadow step-edges.
    """

    takes_guide = True

    def __init__(self, c, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat", sigma_tan=1.5):
        super().__init__()
        assert c % groups == 0
        self.c, self.g, self.s, self.orient = c, groups, len(sigmas), orient
        self.jet = SeparableJet(c, sigmas)
        # Per group: 2 orientation (c2, s2) + 1 anisotropy logit (beta_t) + S scale logits
        self.head = ParamHead(c, groups * (3 + self.s), source)
        size = 2 * math.ceil(3 * sigma_tan) + 1
        g0, _, _ = gaussian_1d(sigma_tan, size)
        self.pad_t = size // 2
        self.register_buffer("g0_h", g0.repeat(c, 1)[:, None, None, :])
        self.register_buffer("g0_v", g0.repeat(c, 1)[:, None, :, None])
        self.tan_g2 = SeparableG2(c, (sigma_tan,))
        self.last_theta = None
        self.last_c2s2 = None

    def forward(self, x, guide=None):
        b, c, h, w = x.shape
        resp = self.jet(x).view(b, self.g, c // self.g, self.s, 6, h, w)
        p = self.head(x, guide).view(b, self.g, -1, h, w)
        c2, s2 = orientation(p[:, :, :2], self.orient)                       # (B,G,H,W)
        self.last_c2s2 = (c2, s2)
        self.last_theta = 0.5 * torch.atan2(s2, c2).detach()

        # Bounded non-negative tangential elongation weight beta_t in (0, 0.5)
        beta_t = 0.5 * torch.sigmoid(p[:, :, 2:3])                           # (B,G,1,H,W)
        scale_w = p[:, :, 3:].softmax(2)[:, :, None, :, None]                # (B,G,1,S,1,H,W)

        r0, rx, ry, rxx, rxy, ryy = resp.unbind(4)                           # (B,G,C/G,S,H,W)
        c2_4d, s2_4d = c2[:, :, None, None], s2[:, :, None, None]

        r2_norm, r2_tang = steer_g2(rxx, rxy, ryy, c2_4d, s2_4d)
        r1_norm_sq, _ = steer_g2(rx * rx, rx * ry, ry * ry, c2_4d, s2_4d)
        quad_energy = torch.sqrt(r2_norm * r2_norm + F.relu(r1_norm_sq) + 1e-6)

        # Sign-corrected ridge (positive at crack center) & non-negative LeRF anisotropic feature smoother
        r_ridge = -r2_norm
        r_lerf = r0 + beta_t[:, :, :, None] * r2_tang

        stacked = torch.stack([r_lerf, r_ridge, r2_tang, quad_energy], 4)    # (B,G,C/G,S,4,H,W)
        agg = (stacked * scale_w).sum(3)                                     # (B,G,C/G,4,H,W)
        lerf_agg, ridge_agg, tang_agg, quad_agg = agg.unbind(3)

        # Smooth cross-crack ridge along the shared tangent with strictly non-negative K_aniso = G0 + beta_t * d_tt^2 G0
        rn_flat = ridge_agg.reshape(b, c, h, w)
        g0_rn = F.conv2d(F.conv2d(rn_flat, self.g0_h, padding=(0, self.pad_t), groups=c),
                         self.g0_v, padding=(self.pad_t, 0), groups=c).view(b, self.g, c // self.g, h, w)
        t_resp = self.tan_g2(rn_flat).view(b, self.g, c // self.g, 3, h, w)
        txx, txy, tyy = t_resp.unbind(3)
        c2_3d, s2_3d = c2[:, :, None], s2[:, :, None]
        _, d2_tangent = steer_g2(txx, txy, tyy, c2_3d, s2_3d)
        ridge_smooth = g0_rn + beta_t * d2_tangent

        out = torch.stack([lerf_agg, ridge_smooth, tang_agg, quad_agg], 3)   # (B,G,C/G,4,H,W)
        return out.reshape(b, 4 * c, h, w)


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
    kind='lerf'   Exact LeRF-PyTorch parameterization (atan2-free double-angle quadratic form + direct inverse scales)
    kind='iso'    isotropic Gaussian with per-pixel sigma
    kind='free'   unconstrained kernel weights (involution-style)
    """

    takes_guide = True

    def __init__(self, c, kind="aniso", k=7, groups=4, orient="double", source="feat"):
        super().__init__()
        self.c, self.k, self.g, self.kind, self.orient = c, k, groups, kind, orient
        per_group = {"aniso": 4, "lerf": 4, "iso": 1, "free": k * k}[kind]
        self.head = ParamHead(c, groups * per_group, source)
        r = k // 2
        dy, dx = torch.meshgrid(torch.arange(-r, r + 1.0), torch.arange(-r, r + 1.0), indexing="ij")
        self.register_buffer("dx", dx.reshape(1, 1, -1, 1, 1))
        self.register_buffer("dy", dy.reshape(1, 1, -1, 1, 1))
        self.last_theta = None
        self.last_c2s2 = None

    def kernel(self, p):
        b, _, h, w = p.shape
        p = p.view(b, self.g, -1, h, w)
        if self.kind == "free":
            return p
        if self.kind == "iso":
            sig = 0.5 + F.softplus(p[:, :, 0:1])
            logits = -(self.dx ** 2 + self.dy ** 2) / (2 * sig ** 2)
        elif self.kind == "lerf":
            c2, s2 = orientation(p[:, :, :2], self.orient)
            self.last_c2s2 = (c2, s2)
            self.last_theta = (0.5 * torch.atan2(s2, c2)).detach()
            c2_k, s2_k = c2[:, :, None], s2[:, :, None]
            # Exact double-angle quadratic form without atan2/cos/sin branch-cut discontinuity
            dx2, dxy, dy2 = self.dx * self.dx, self.dx * self.dy, self.dy * self.dy
            v2, u2 = steer_g2(dx2, dxy, dy2, c2_k, s2_k)
            # Direct inverse scales (1/sigma_along, 1/sigma_across) as in LeRF-PyTorch
            inv_sa = 0.25 + 1.75 * torch.sigmoid(p[:, :, 2:3])
            inv_sc = 0.25 + 1.75 * torch.sigmoid(p[:, :, 3:4])
            logits = -0.5 * (u2 * (inv_sa ** 2) + v2 * (inv_sc ** 2))
        else:
            c2, s2 = orientation(p[:, :, :2], self.orient)
            self.last_c2s2 = (c2, s2)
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
def make_block(kind: str, c: int, sigmas=(1.0, 2.0), groups=4, orient="double", source="feat", k=7,
               init_gamma: float = 0.0, post_relu: bool = True):
    kw = dict(init_gamma=init_gamma, post_relu=post_relu)
    if kind == "none":
        return None
    if kind == "conv":
        return Residual(DWConv(c), c, c, **kw)
    if kind == "strip":
        return Residual(StripDW(c), c, 2 * c, **kw)
    if kind == "g2_bank":
        return Residual(G2Bank(c, sigma=sigmas[0]), c, 2 * c, **kw)
    if kind == "log":
        return Residual(SteerableRidge(c, sigmas, groups, orient, source, steer=False), c, c, **kw)
    if kind == "g2_ridge":
        return Residual(SteerableRidge(c, sigmas, groups, orient, source), c, 2 * c, **kw)
    if kind == "g2_aniso_fast":
        return Residual(SteerableRidgeAniso(c, sigmas, groups, orient, source), c, 2 * c, **kw)
    if kind == "g_jet":
        return Residual(SteerableJet(c, sigmas, groups, orient, source), c, 4 * c, **kw)
    if kind == "g2_g4":
        return Residual(SteerableG2G4(c, sigmas, groups, orient, source), c, 4 * c, **kw)
    if kind == "g2_eigen":
        return Residual(HessianEigenRidge(c, sigmas, groups, source), c, 4 * c, **kw)
    if kind == "g2_lerf":
        kw_lerf = dict(init_gamma=(0.1 if init_gamma == 0.0 else init_gamma), post_relu=post_relu)
        return Residual(SteerableLeRF(c, sigmas, groups, orient, source), c, 4 * c, **kw_lerf)
    if kind in ("aniso_gauss", "aniso_lerf", "iso_gauss", "dyn_free"):
        sub = {"aniso_gauss": "aniso", "aniso_lerf": "lerf", "iso_gauss": "iso", "dyn_free": "free"}[kind]
        kw_sub = dict(init_gamma=(0.1 if (kind == "aniso_lerf" and init_gamma == 0.0) else init_gamma), post_relu=post_relu)
        return Residual(DynamicKernel(c, sub, k, groups, orient, source), c, c, **kw_sub)
    if kind == "g2_ridge+aniso":
        op = Sequential2(SteerableRidge(c, sigmas, groups, orient, source),
                         DynamicKernel(2 * c, "aniso", k, groups, orient, source="feat"))
        return Residual(op, c, 2 * c, **kw)
    if kind == "dcn":
        return Residual(DeformDW(c), c, c, **kw)
    if kind == "dsconv":
        return Residual(DSConv(c), c, 2 * c, **kw)
    raise ValueError(f"unknown block kind: {kind}")


BLOCK_KINDS = ["none", "conv", "strip", "g2_bank", "log", "iso_gauss", "aniso_gauss", "aniso_lerf", "dyn_free",
               "dcn", "dsconv", "g2_ridge", "g2_ridge+aniso", "g2_aniso_fast",
               "g_jet", "g2_g4", "g2_eigen", "g2_lerf"]
