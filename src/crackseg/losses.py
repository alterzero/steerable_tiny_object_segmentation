"""Loss terms, combined by weights from cfg.loss, e.g. {bce: 1, dice: 1, cldice: 0.5}."""
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class CompositeLoss(nn.Module):
    def __init__(self, weights: dict, pos_weight: float | None = None):
        super().__init__()
        self.w = {k: float(v) for k, v in weights.items() if float(v) > 0}
        self.pos_weight = pos_weight

    def forward(self, logits, y):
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
        total = sum(self.w[k] * v for k, v in terms.items())
        return total, {k: v.item() for k, v in terms.items()}
