"""Loss terms, combined by weights from cfg.loss, e.g. {bce: 1, dice: 1, cldice: 0.5}.

Supported terms:
    bce          binary cross-entropy with logits
    dice         soft Dice loss
    focal        binary focal loss
    cldice       original soft-skeleton clDice (Shit et al., CVPR 2021)
    cldice_cal   width-calibrated skeleton-to-skeleton clDice (fixes ribbon-dilation loophole & noncrack spikes)
    boundary     morphological halo/boundary suppression loss (prevents ribbon thickening around cracks)
    orient       self-supervised structure-tensor orientation alignment loss on GT masks (zero extra labels)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.blocks import gaussian_1d


def dice_loss(prob, y, eps=1.0):
    inter = (prob * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (prob.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def focal_loss(logits, y, gamma=2.0, alpha=0.75):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_t = torch.exp(-bce)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    return (a_t * (1 - p_t) ** gamma * bce).mean()


# soft skeleton, Shit et al., "clDice", CVPR 2021
def _erode(x):
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def _dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_skeleton(x, iters=10):
    skel = F.relu(x - _dilate(_erode(x)))
    for _ in range(iters):
        x = _erode(x)
        delta = F.relu(x - _dilate(_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice_loss(prob, y, iters=10, eps=1.0):
    sp, sy = soft_skeleton(prob, iters), soft_skeleton(y, iters)
    tprec = ((sp * y).sum((1, 2, 3)) + eps) / (sp.sum((1, 2, 3)) + eps)
    tsens = ((sy * prob).sum((1, 2, 3)) + eps) / (sy.sum((1, 2, 3)) + eps)
    return (1 - 2 * tprec * tsens / (tprec + tsens)).mean()


def calibrated_cldice_loss(prob, y, iters=10, eps=1.0):
    """Skeleton-to-skeleton clDice masked on positive crack images.

    Standard clDice checks `sp * y` in `tprec`, allowing dilated crack ribbons whose centerline `sp`
    still lies inside `y` while inflating `tsens` (`sy * prob`). Here `tprec` aligns `sp` against the
    1-px dilated GT skeleton `_dilate(sy)` and masks negative (`noncrack`) images cleanly.
    """
    sp, sy = soft_skeleton(prob, iters), soft_skeleton(y, iters)
    sy_tol = _dilate(sy).clamp(0.0, 1.0)
    tprec = ((sp * sy_tol).sum((1, 2, 3)) + eps) / (sp.sum((1, 2, 3)) + eps)
    tsens = ((sy * prob).sum((1, 2, 3)) + eps) / (sy.sum((1, 2, 3)) + eps)
    cld = 1.0 - 2.0 * tprec * tsens / (tprec + tsens + 1e-8)
    has_fg = (y.sum((1, 2, 3)) > 0).float()
    neg_pen = sp.mean((1, 2, 3))
    return (has_fg * cld + (1.0 - has_fg) * neg_pen).mean()


def boundary_loss(prob, y, eps=1.0):
    """Penalises false-positive ribbon thickening in the 2-px morphological halo outside GT cracks."""
    halo = F.relu(_dilate(_dilate(y)) - y)
    halo_fp = (prob * halo).sum((1, 2, 3)) / (halo.sum((1, 2, 3)) + eps)
    bd = F.relu(_dilate(y) - _erode(y))
    bd_l1 = (torch.abs(prob - y) * bd).sum((1, 2, 3)) / (bd.sum((1, 2, 3)) + eps)
    return (halo_fp + 0.5 * bd_l1).mean()


def gt_structure_tensor_c2s2(y: torch.Tensor, sigma_grad: float = 1.0, sigma_tensor: float = 2.0, eps: float = 1e-6):
    """Compute GT crack tangent double-angle (cos 2*theta, sin 2*theta) and active mask from binary mask y."""
    dev, dt = y.device, y.dtype
    kg = 2 * math.ceil(3 * sigma_grad) + 1
    g, d1, _ = gaussian_1d(sigma_grad, kg)
    g, d1 = g.to(dev, dt), d1.to(dev, dt)
    pg = kg // 2
    gx = F.conv2d(F.conv2d(y, d1[None, None, None, :], padding=(0, pg)), g[None, None, :, None], padding=(pg, 0))
    gy = F.conv2d(F.conv2d(y, g[None, None, None, :], padding=(0, pg)), d1[None, None, :, None], padding=(pg, 0))

    kt = 2 * math.ceil(3 * sigma_tensor) + 1
    gt, _, _ = gaussian_1d(sigma_tensor, kt)
    gt = gt.to(dev, dt)
    pt = kt // 2

    def _smooth(t):
        return F.conv2d(F.conv2d(t, gt[None, None, None, :], padding=(0, pt)), gt[None, None, :, None], padding=(pt, 0))

    jxx = _smooth(gx * gx)
    jxy = _smooth(gx * gy)
    jyy = _smooth(gy * gy)
    # Normal angle phi has (cos 2phi, sin 2phi) proportional to (jxx - jyy, 2*jxy).
    # Crack tangent theta = phi + pi/2 negates the double-angle vector:
    dx2 = jyy - jxx
    dy2 = -2.0 * jxy
    norm = torch.sqrt(dx2 * dx2 + dy2 * dy2 + eps * eps)
    c2_gt = dx2 / norm
    s2_gt = dy2 / norm
    energy = jxx + jyy
    weight = (energy > 1e-3).float() * (norm / (energy + eps)).clamp(0.0, 1.0)
    return c2_gt, s2_gt, weight


def orientation_loss(c2s2_by_stride: dict, y: torch.Tensor, eps: float = 1.0):
    """Self-supervised cosine alignment loss between predicted (c2, s2) and GT mask structure tensor."""
    if not c2s2_by_stride:
        return y.new_tensor(0.0)
    c2_gt_full, s2_gt_full, w_full = gt_structure_tensor_c2s2(y)
    total = y.new_tensor(0.0)
    for _, (c2_pred, s2_pred) in c2s2_by_stride.items():
        sz = c2_pred.shape[-2:]
        c2_t = F.interpolate(c2_gt_full, size=sz, mode="area")
        s2_t = F.interpolate(s2_gt_full, size=sz, mode="area")
        w_t = F.interpolate(w_full, size=sz, mode="area")
        t_norm = torch.sqrt(c2_t * c2_t + s2_t * s2_t + 1e-6)
        c2_t, s2_t = c2_t / t_norm, s2_t / t_norm
        cos_err = 1.0 - (c2_pred * c2_t + s2_pred * s2_t)
        total = total + ((cos_err * w_t).sum((2, 3)) / (w_t.sum((2, 3)) + eps)).mean()
    return total / len(c2s2_by_stride)


class CompositeLoss(nn.Module):
    def __init__(self, weights: dict, pos_weight: float | None = None):
        super().__init__()
        self.w = {k: float(v) for k, v in weights.items() if float(v) > 0}
        self.pos_weight = pos_weight

    def forward(self, logits, y, model=None):
        prob = torch.sigmoid(logits)
        terms = {}
        if "bce" in self.w:
            pw = torch.tensor(self.pos_weight, device=logits.device) if self.pos_weight else None
            terms["bce"] = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
        if "dice" in self.w:
            terms["dice"] = dice_loss(prob, y)
        if "focal" in self.w:
            terms["focal"] = focal_loss(logits, y)
        if "cldice" in self.w:
            terms["cldice"] = cldice_loss(prob, y)
        if "cldice_cal" in self.w:
            terms["cldice_cal"] = calibrated_cldice_loss(prob, y)
        if "boundary" in self.w:
            terms["boundary"] = boundary_loss(prob, y)
        if "orient" in self.w and model is not None and hasattr(model, "c2s2"):
            terms["orient"] = orientation_loss(model.c2s2(), y)
        total = sum(self.w[k] * v for k, v in terms.items())
        if model is not None and getattr(model, "_aux_logits", None) and getattr(model, "aux_weight", 0.0) > 0:
            aux_w = float(model.aux_weight)
            for idx, aux_l in enumerate(model._aux_logits):
                aux_p = torch.sigmoid(aux_l)
                aux_t = 0.0
                if "bce" in self.w:
                    pw = torch.tensor(self.pos_weight, device=aux_l.device) if self.pos_weight else None
                    aux_t = aux_t + self.w["bce"] * F.binary_cross_entropy_with_logits(aux_l, y, pos_weight=pw)
                if "dice" in self.w:
                    aux_t = aux_t + self.w["dice"] * dice_loss(aux_p, y)
                terms[f"aux{idx+1}"] = aux_t
                total = total + aux_w * aux_t
        return total, {k: v.item() for k, v in terms.items()}
