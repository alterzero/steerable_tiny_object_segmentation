"""E9: do the predicted orientations follow the cracks? Quantitative angle error + figures.

    python tools/orientation_eval.py --run runs/E1_main/ours_s0 --split splits/crackseg9k_s0/test.txt --figures 12

Ground-truth crack direction comes from the structure tensor of the ground-truth mask, read at
skeleton pixels. The predicted angle of each group is upsampled in double-angle form. Error is in
degrees, in [0, 90]; a random orientation gives 45 on average. Because `steer_g2` outputs both
[normal, tangent] responses before a 1x1 projection, shifting theta by 90 deg simply swaps the
normal and tangent channels (pi/2 gauge symmetry). We therefore report both the raw tangent error
in [0, 90] and the gauge-invariant axial alignment error min(err, 90 - err) in [0, 45] (random = 22.5).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_image, read_mask, read_split, to_tensor  # noqa: E402
from crackseg.engine import device_of, load_trained, pad_to_multiple  # noqa: E402


def gt_direction(mask: np.ndarray, sigma=2.0) -> np.ndarray:
    f = ndimage.gaussian_filter(mask.astype(np.float32), 1.0)
    gy, gx = np.gradient(f)
    jxx = ndimage.gaussian_filter(gx * gx, sigma)
    jxy = ndimage.gaussian_filter(gx * gy, sigma)
    jyy = ndimage.gaussian_filter(gy * gy, sigma)
    normal = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    return normal + np.pi / 2                       # crack runs perpendicular to the gradient


def upsample_theta(theta: torch.Tensor, size):
    """theta (B,G,h,w) -> (G,H,W) via double-angle components so 0 and pi blend correctly."""
    c, s = torch.cos(2 * theta), torch.sin(2 * theta)
    c = F.interpolate(c, size, mode="bilinear", align_corners=False)
    s = F.interpolate(s, size, mode="bilinear", align_corners=False)
    return (0.5 * torch.atan2(s, c))[0].cpu().numpy()


def angle_err(a, b):
    d = np.abs(np.angle(np.exp(2j * (a - b)))) / 2
    return np.degrees(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--figures", type=int, default=8)
    a = ap.parse_args()
    dev = device_of({})
    model, cfg = load_trained(a.run, dev)
    if not hasattr(model, "thetas"):
        raise SystemExit("this model has no steerable blocks")
    items = [it for it in read_split(a.split) if read_mask(it[1]).any()][: a.max_images]
    out = a.run / "orientation"
    out.mkdir(exist_ok=True)

    errs = {}
    for n, (img_p, mask_p, _) in enumerate(items):
        img, gt = read_image(img_p), read_mask(mask_p)
        x, _ = to_tensor(img, gt)
        xp, (h, w) = pad_to_multiple(x[None].to(dev), cfg["data"].get("eval_pad", 32))
        with torch.no_grad():
            prob = torch.sigmoid(model(xp))[0, 0, :h, :w].cpu().numpy()
        thetas = model.thetas()
        if not thetas:
            raise SystemExit("blocks expose no orientation (block kind without steering?)")
        skel = skeletonize(gt.astype(bool))
        ref = gt_direction(gt)[skel]
        for stride, th in thetas.items():
            up = upsample_theta(th, xp.shape[-2:])[:, :h, :w]
            for g in range(up.shape[0]):
                errs.setdefault(f"stride{stride}_group{g}", []).append(angle_err(up[g][skel], ref))
        if n < a.figures:
            stride = min(thetas)
            up = upsample_theta(thetas[stride], xp.shape[-2:])[:, :h, :w]
            g = 0
            hsv = np.zeros((h, w, 3), np.uint8)
            hsv[..., 0] = ((up[g] % np.pi) / np.pi * 179).astype(np.uint8)
            hsv[..., 1] = 255
            hsv[..., 2] = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
            theta_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            panel = np.concatenate([img, np.repeat(gt[..., None] * 255, 3, 2),
                                    np.repeat((prob * 255).astype(np.uint8)[..., None], 3, 2), theta_rgb], 1)
            cv2.imwrite(str(out / f"{Path(img_p).stem}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    summary = {}
    for k, v in errs.items():
        arr = np.concatenate(v)
        mean_raw = float(np.mean(arr))
        med_raw = float(np.median(arr))
        mode = "normal (90 deg)" if med_raw > 45.0 else "tangent (0 deg)"
        aligned = 90.0 - arr if med_raw > 45.0 else arr
        summary[k] = {
            "mean_deg": mean_raw,
            "median_deg": med_raw,
            "locked_axis": mode,
            "axial_mean_deg": float(np.mean(aligned)),
            "axial_median_deg": float(np.median(aligned)),
        }
    summary["random_baseline_mean_deg"] = 45.0
    summary["random_axial_baseline_mean_deg"] = 22.5
    (out / "orientation_error.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
