import cv2
import numpy as np

from crackseg.metrics import PerImage, summarize, width_map


def crack(width=1):
    m = np.zeros((64, 64), np.uint8)
    cv2.line(m, (5, 10), (58, 50), 1, width)
    return m.astype(bool)


def test_perfect_prediction():
    gt = crack(3)
    s = summarize([PerImage(gt.astype(np.float32), gt)])
    assert s["iou_crack"] == 1 and s["cldice"] == 1 and abs(s["ods"] - 1) < 1e-9


def test_empty_prediction_scores_zero_crack_iou():
    gt = crack(3)
    s = summarize([PerImage(np.zeros(gt.shape, np.float32), gt)])
    assert s["iou_crack"] == 0 and s["recall"] == 0


def test_width_map_is_exact_on_horizontal_bands():
    for w in (1, 2, 3, 5, 8):
        m = np.zeros((40, 64), bool)
        m[20:20 + w, 4:60] = True
        wm = width_map(m)
        assert np.median(wm[m]) in (w, w - 1), (w, np.median(wm[m]))


def test_tolerance_forgives_one_pixel_shift():
    gt = crack(1)
    shifted = np.roll(gt, 1, axis=0).astype(np.float32)
    strict = summarize([PerImage(shifted, gt, tol=0)])["ods"]
    loose = summarize([PerImage(shifted, gt, tol=2)])["ods"]
    assert loose > 0.95 and strict < loose
