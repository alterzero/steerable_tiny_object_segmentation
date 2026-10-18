"""Crack segmentation metrics, computed per image from probability maps.

Pixel metrics (crack IoU, mIoU, P/R/F1) are accumulated over the whole set, not averaged per image.
ODS/OIS follow the edge-detection convention used in crack papers (optional pixel tolerance).
clDice measures topology (centre-line overlap); width-stratified recall tests the thin-crack claim.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

THRESHOLDS = np.linspace(0.01, 0.99, 99)
# Width estimate = 2 * EDT - 1 at the nearest skeleton pixel: exact for odd widths, w - 1 for even
# ones (the skeleton sits one row off-centre). Half-integer edges make the bins exact:
WIDTH_BINS = {"thin": (0, 2.5), "medium": (2.5, 6.5), "wide": (6.5, 1e9)}   # 1-2 px, 3-6 px, >= 7 px


def _tolerant(pred, gt, tol):
    if tol <= 0:
        return pred & gt, pred & gt
    st = ndimage.generate_binary_structure(2, 1)
    gt_d = ndimage.binary_dilation(gt, st, iterations=tol)
    pr_d = ndimage.binary_dilation(pred, st, iterations=tol)
    return pred & gt_d, gt & pr_d          # matched predictions, matched ground truth


def cldice(pred, gt):
    if gt.sum() == 0 and pred.sum() == 0:
        return 1.0
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def width_map(gt):
    """Local crack width for every crack pixel, from its nearest skeleton pixel.

    The EDT at the centre of a w-pixel band is (w + 1) / 2, so width = 2 * EDT - 1.
    """
    if gt.sum() == 0:
        return np.zeros(gt.shape, np.float32)
    dist = ndimage.distance_transform_edt(gt)
    skel = skeletonize(gt)
    if skel.sum() == 0:
        return np.where(gt, 1.0, 0.0).astype(np.float32)
    _, (iy, ix) = ndimage.distance_transform_edt(~skel, return_indices=True)
    return np.where(gt, 2 * dist[iy, ix] - 1, 0).astype(np.float32)


class PerImage:
    """Everything needed from one image; keeps the per-threshold counts for ODS/OIS."""

    def __init__(self, prob: np.ndarray, gt: np.ndarray, thr=0.5, tol=0, with_width=True):
        gt = gt.astype(bool)
        pred = prob >= thr
        self.tp = int((pred & gt).sum())
        self.fp = int((pred & ~gt).sum())
        self.fn = int((~pred & gt).sum())
        self.tn = int(pred.size - self.tp - self.fp - self.fn)
        self.cldice = cldice(pred, gt)
        self.has_crack = bool(gt.any())
        # threshold sweep (with tolerance) for ODS / OIS
        self.sweep = np.zeros((len(THRESHOLDS), 3), np.int64)   # matched_pred, n_pred, matched_gt
        for i, t in enumerate(THRESHOLDS):
            p = prob >= t
            mp, mg = _tolerant(p, gt, tol)
            self.sweep[i] = (mp.sum(), p.sum(), mg.sum())
        self.n_gt = int(gt.sum())
        self.width_hits = np.zeros((len(WIDTH_BINS), 2), np.int64)  # detected, total
        if with_width and self.has_crack:
            wmap = width_map(gt)
            for i, (lo, hi) in enumerate(WIDTH_BINS.values()):
                sel = gt & (wmap >= lo) & (wmap < hi)
                self.width_hits[i] = ((pred & sel).sum(), sel.sum())

    @property
    def iou(self):
        d = self.tp + self.fp + self.fn
        return 1.0 if d == 0 else self.tp / d

    @property
    def f1(self):
        d = 2 * self.tp + self.fp + self.fn
        return 1.0 if d == 0 else 2 * self.tp / d


def _f(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def summarize(items: list[PerImage]) -> dict:
    tp = sum(i.tp for i in items); fp = sum(i.fp for i in items)
    fn = sum(i.fn for i in items); tn = sum(i.tn for i in items)
    iou_c = tp / max(tp + fp + fn, 1)
    iou_b = tn / max(tn + fp + fn, 1)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)

    sw = np.sum([i.sweep for i in items], 0)
    n_gt = sum(i.n_gt for i in items)
    p_t = sw[:, 0] / np.maximum(sw[:, 1], 1)
    r_t = sw[:, 2] / max(n_gt, 1)
    f_t = np.where(p_t + r_t > 0, 2 * p_t * r_t / np.maximum(p_t + r_t, 1e-12), 0)
    ods_i = int(f_t.argmax())
    ois = []
    for i in items:
        if i.n_gt == 0:
            continue
        p = i.sweep[:, 0] / np.maximum(i.sweep[:, 1], 1)
        r = i.sweep[:, 2] / i.n_gt
        ois.append(max(_f(a, b) for a, b in zip(p, r)))

    wh = np.sum([i.width_hits for i in items], 0)
    out = {
        "n_images": len(items),
        "iou_crack": iou_c, "iou_bg": iou_b, "miou": (iou_c + iou_b) / 2,
        "precision": prec, "recall": rec, "f1": _f(prec, rec),
        "ods": float(f_t[ods_i]), "ods_thr": float(THRESHOLDS[ods_i]),
        "ois": float(np.mean(ois)) if ois else float("nan"),
        "cldice": float(np.mean([i.cldice for i in items if i.has_crack])) if any(i.has_crack for i in items) else float("nan"),
    }
    for name, (hit, tot) in zip(WIDTH_BINS, wh):
        out[f"recall_{name}"] = hit / tot if tot else float("nan")
    return out
