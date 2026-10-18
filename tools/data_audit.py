"""E0: dataset statistics and the resolution ceiling. No training.

    python tools/data_audit.py --split splits/crackseg9k_s0/train.txt --out results/E0

1. Per source: image count, empty-mask share, crack-pixel share, crack-width percentiles.
2. Resolution ceiling: downsample each ground-truth mask by stride s, upsample it back
   (bilinear, threshold 0.5) and score it against the original. This is the best any decoder
   whose last feature map has stride s could do with plain interpolation, and it decides the
   output stride of the network (cfg.model.out_stride).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.morphology import skeletonize
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_mask, read_split  # noqa: E402
from crackseg.metrics import PerImage, summarize  # noqa: E402

STRIDES = (1, 2, 4, 8, 16)


def reconstruct(mask: np.ndarray, s: int, mode: str) -> np.ndarray:
    if s == 1:
        return mask.astype(np.float32)
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    h, w = mask.shape
    low = F.avg_pool2d(t, s, ceil_mode=True) if mode == "area" else F.max_pool2d(t, s, ceil_mode=True)
    return F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="split file(s) to audit, usually train.txt", nargs="+")
    ap.add_argument("--out", default="results/E0")
    ap.add_argument("--max-images", type=int, default=0, help="subsample for a quick look (0 = all)")
    a = ap.parse_args()
    items = [it for s in a.split for it in read_split(s)]
    if a.max_images:
        items = items[:: max(1, len(items) // a.max_images)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    stats = defaultdict(lambda: {"n": 0, "empty": 0, "crack_px": 0, "px": 0, "widths": []})
    recon = {(s, m): [] for s in STRIDES for m in ("area", "max")}
    for _, mask_p, src in items:
        gt = read_mask(mask_p).astype(bool)
        st = stats[src]
        st["n"] += 1
        st["px"] += gt.size
        st["crack_px"] += int(gt.sum())
        if not gt.any():
            st["empty"] += 1
            continue
        skel = skeletonize(gt)
        st["widths"].extend((2 * ndimage.distance_transform_edt(gt)[skel] - 1).tolist())
        for s in STRIDES:
            for m in ("area", "max"):
                recon[(s, m)].append(PerImage(reconstruct(gt, s, m), gt, 0.5, 0, with_width=True))

    rows = []
    for src, st in sorted(stats.items()):
        w = np.array(st["widths"]) if st["widths"] else np.array([np.nan])
        rows.append({"source": src, "images": st["n"], "empty_share": st["empty"] / st["n"],
                     "crack_px_share": st["crack_px"] / st["px"],
                     "width_p10": np.nanpercentile(w, 10), "width_p50": np.nanpercentile(w, 50),
                     "width_p90": np.nanpercentile(w, 90), "share_thin_1-2px": float(np.mean(w < 2.5))})
    with open(out / "sources.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    ceil_rows = []
    for (s, m), per in recon.items():
        r = summarize(per)
        ceil_rows.append({"stride": s, "down": m, "iou_crack": r["iou_crack"], "cldice": r["cldice"],
                          **{k: r[k] for k in r if k.startswith("recall_")}})
    with open(out / "resolution_ceiling.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(ceil_rows[0]))
        wr.writeheader()
        wr.writerows(ceil_rows)

    print(json.dumps(rows, indent=1, default=float))
    print("\nresolution ceiling (upper bound for a decoder ending at this stride):")
    for r in ceil_rows:
        print(f"  stride {r['stride']:2d} {r['down']:4s}  IoU {r['iou_crack']:.3f}  clDice {r['cldice']:.3f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in r.items() if k.startswith("recall_")))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
