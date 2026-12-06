"""Generate qualitative prediction panels for Best, Mid (Median), and Worst test samples.

Usage:
    python tools/qualitative_samples.py --run runs/E1_main/ours_mbv3_s0 --split splits/crackseg9k_s0/test.txt
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_image, read_mask, read_split, to_tensor  # noqa: E402
from crackseg.engine import device_of, load_trained, pad_to_multiple  # noqa: E402

# Map filename prefix to canonical source name used in manuscript
SOURCE_MAP = {
    "a": "Volker",
    "b": "Rissbilder",
    "c": "DeepCrack",
    "d": "GAPS384",
    "e": "Eugen_Miller",
    "f": "CrackTree200",
    "g": "CERTH",
    "CFD": "CFD",
    "crack500": "CRACK500",
    "SDNET2018": "SDNET2018",
    "noncrack": "noncrack",
}


def canonical_source(src: str, name: str) -> str:
    if src in SOURCE_MAP:
        return SOURCE_MAP[src]
    prefix = name.split("_")[0]
    return SOURCE_MAP.get(prefix, src)


def upsample_theta(theta: torch.Tensor, size):
    """theta (B,G,h,w) -> (G,H,W) via double-angle components so 0 and pi blend smoothly."""
    c, s = torch.cos(2 * theta), torch.sin(2 * theta)
    c = F.interpolate(c, size, mode="bilinear", align_corners=False)
    s = F.interpolate(s, size, mode="bilinear", align_corners=False)
    return (0.5 * torch.atan2(s, c))[0].cpu().numpy()


def render_sample_row(
    img: np.ndarray,
    gt: np.ndarray,
    prob: np.ndarray,
    theta_map: np.ndarray | None,
    thr: float,
    title: str,
    tile_size: int = 320,
) -> np.ndarray:
    """Render a 5-column visual strip:
    [Input RGB | Ground Truth | Pred Prob (Heatmap/Gray) | Pred Binary Mask | TP/FP/FN Error Overlay]
    """
    h, w = gt.shape
    pred_bin = prob >= thr
    gt_bin = gt > 0.5

    # 1. Input RGB
    col_img = img.copy()

    # 2. Ground Truth (white on black)
    col_gt = np.repeat((gt_bin.astype(np.uint8) * 255)[..., None], 3, axis=2)

    # 3. Predicted Probability Map (continuous [0, 1])
    prob_u8 = np.clip(np.round(prob * 255), 0, 255).astype(np.uint8)
    col_prob = np.repeat(prob_u8[..., None], 3, axis=2)

    # 4. Binary Predicted Mask (p >= thr)
    col_bin = np.repeat((pred_bin.astype(np.uint8) * 255)[..., None], 3, axis=2)

    # 5. Error Map Overlay on dimmed RGB:
    #    Green = TP (correct crack), Red = FP (over-prediction), Cyan/Blue = FN (missed crack)
    col_err = (img.astype(np.float32) * 0.35).astype(np.uint8)
    tp = pred_bin & gt_bin
    fp = pred_bin & (~gt_bin)
    fn = (~pred_bin) & gt_bin
    col_err[tp] = [40, 235, 80]     # Bright Green: True Positive
    col_err[fp] = [245, 55, 55]     # Bright Red: False Positive
    col_err[fn] = [50, 180, 255]    # Bright Cyan-Blue: False Negative

    cols = [col_img, col_gt, col_prob, col_bin, col_err]
    col_labels = [
        "1. Input Image",
        "2. Ground Truth",
        "3. Pred Prob p(x)",
        f"4. Pred Mask (t={thr:.2f})",
        "5. Overlay (G:TP R:FP B:FN)",
    ]

    if theta_map is not None:
        hsv = np.zeros((h, w, 3), np.uint8)
        hsv[..., 0] = ((theta_map % np.pi) / np.pi * 179).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(prob * 255 * 1.25, 0, 255).astype(np.uint8)
        col_theta = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        cols.append(col_theta)
        col_labels.append("6. Steered Angle (HSV)")

    # Resize each tile to (tile_size, tile_size) with a thin border and column header
    tiles = []
    for c_img, c_lbl in zip(cols, col_labels):
        resized = cv2.resize(c_img, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST if c_img is col_gt or c_img is col_bin else cv2.INTER_AREA)
        # Add column sub-header
        sub_h = 26
        sub_bar = np.full((sub_h, tile_size, 3), 38, dtype=np.uint8)
        cv2.putText(
            sub_bar,
            c_lbl,
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        tile = np.vstack([sub_bar, resized])
        # Add 2px separator border
        tile = cv2.copyMakeBorder(tile, 0, 2, 1, 1, cv2.BORDER_CONSTANT, value=(70, 70, 70))
        tiles.append(tile)

    row_strip = np.hstack(tiles)
    # Add top title banner with sample metadata & metrics
    banner_h = 34
    banner = np.full((banner_h, row_strip.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(
        banner,
        title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 230, 120),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([banner, row_strip])


def select_diverse_samples(rows: list[dict], k: int = 4) -> dict[str, list[dict]]:
    """Select diverse Best, Mid (Median), and Worst crack samples across datasets."""
    crack_rows = [r for r in rows if str(r["has_crack"]).lower() == "true"]
    for r in crack_rows:
        r["iou"] = float(r["iou"])
        r["f1"] = float(r["f1"])
        r["cldice"] = float(r["cldice"])
        r["canon_source"] = canonical_source(r["source"], r["name"])

    crack_rows.sort(key=lambda r: r["iou"], reverse=True)
    n = len(crack_rows)

    # 1. Best tier: pick top samples from distinct sources (including both thin & wide cracks)
    best_selected = []
    seen_sources = set()
    for r in crack_rows[: int(n * 0.12)]:
        if r["canon_source"] not in seen_sources:
            best_selected.append(r)
            seen_sources.add(r["canon_source"])
        if len(best_selected) >= k:
            break

    # 2. Mid tier: around the median (50th percentile) across distinct sources
    mid_idx = n // 2
    window = crack_rows[max(0, mid_idx - 120) : min(n, mid_idx + 120)]
    window.sort(key=lambda r: abs(r["iou"] - crack_rows[mid_idx]["iou"]))
    mid_selected = []
    seen_sources = set()
    for r in window:
        if r["canon_source"] not in seen_sources:
            mid_selected.append(r)
            seen_sources.add(r["canon_source"])
        if len(mid_selected) >= k:
            break

    # 3. Worst tier: from the bottom positive crack samples (excluding pure 0-pixel GT noise if possible,
    #    taking both 0 < IoU < 0.18 and complete misses from distinct sources)
    bottom_pool = list(reversed(crack_rows[-int(n * 0.10) :]))
    # Mix 1-2 complete/near misses (IoU < 0.05) and 2-3 low-IoU partial detections (0.05 <= IoU <= 0.18)
    near_miss = [r for r in bottom_pool if 0.02 <= r["iou"] <= 0.18]
    hard_miss = [r for r in bottom_pool if r["iou"] < 0.02]
    worst_selected = []
    seen_sources = set()
    for pool in (hard_miss[:15], near_miss, bottom_pool):
        for r in pool:
            if r["canon_source"] not in seen_sources and r not in worst_selected:
                worst_selected.append(r)
                seen_sources.add(r["canon_source"])
            if len(worst_selected) >= k:
                break
        if len(worst_selected) >= k:
            break
    worst_selected.sort(key=lambda r: r["iou"])

    return {"best": best_selected, "mid": mid_selected, "worst": worst_selected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/E1_main/ours_mbv3_s0"))
    ap.add_argument("--split", type=Path, default=Path("splits/crackseg9k_s0/test.txt"))
    ap.add_argument("--k", type=int, default=4, help="Number of samples per tier (best/mid/worst)")
    ap.add_argument("--thr", type=float, default=0.5, help="Binarization threshold")
    ap.add_argument("--out-dir", type=Path, default=Path("results/qualitative"))
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()

    csv_path = args.run / "test_per_image.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}")

    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    tiers = select_diverse_samples(rows, k=args.k)

    # Map image stem -> (img_path, mask_path, src)
    split_items = read_split(args.split)
    by_name = {Path(img_p).stem: (img_p, mask_p, src) for img_p, mask_p, src in split_items}

    dev = device_of({})
    model, cfg = load_trained(args.run, dev)
    eval_pad = cfg["data"].get("eval_pad", 32)

    run_tag = args.run.name
    out_dir = args.out_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_info = {"run": str(args.run), "thr": args.thr, "tiers": {}}

    for tier_name, tier_rows in tiers.items():
        tier_strips = []
        summary_info["tiers"][tier_name] = []
        for idx, r in enumerate(tier_rows, 1):
            name = r["name"]
            img_p, mask_p, _ = by_name[name]
            img, gt = read_image(img_p), read_mask(mask_p)
            x, _ = to_tensor(img, gt)
            xp, (h, w) = pad_to_multiple(x[None].to(dev), eval_pad)
            with torch.no_grad():
                prob = torch.sigmoid(model(xp))[0, 0, :h, :w].cpu().numpy()
            theta_map = None
            if hasattr(model, "thetas"):
                thetas = model.thetas()
                if thetas:
                    min_s = min(thetas)
                    theta_map = upsample_theta(thetas[min_s], xp.shape[-2:])[0, :h, :w]

            gt_pixels = int((gt > 0.5).sum())
            pred_pixels = int((prob >= args.thr).sum())
            title = (
                f"[{tier_name.upper()} #{idx}] {name} ({r['canon_source']})  |  "
                f"IoU: {r['iou']*100:.1f}%   F1: {r['f1']*100:.1f}%   clDice: {r['cldice']*100:.1f}%  |  "
                f"GT px: {gt_pixels}   Pred px: {pred_pixels}"
            )
            strip = render_sample_row(img, gt, prob, theta_map, args.thr, title)
            tier_strips.append(strip)

            indiv_name = f"{run_tag}_{tier_name}_{idx}_{name}.png"
            indiv_path = out_dir / indiv_name
            cv2.imwrite(str(indiv_path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
            if args.artifact_dir is not None:
                args.artifact_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(indiv_path, args.artifact_dir / indiv_name)

            summary_info["tiers"][tier_name].append(
                {
                    "rank_in_tier": idx,
                    "name": name,
                    "source": r["canon_source"],
                    "iou": round(r["iou"], 4),
                    "f1": round(r["f1"], 4),
                    "cldice": round(r["cldice"], 4),
                    "gt_pixels": gt_pixels,
                    "pred_pixels": pred_pixels,
                    "file": indiv_name,
                }
            )

        # Save combined grid for the tier
        grid = np.vstack(tier_strips)
        grid_name = f"{run_tag}_{tier_name}_grid.png"
        grid_path = out_dir / grid_name
        cv2.imwrite(str(grid_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        if args.artifact_dir is not None:
            shutil.copy2(grid_path, args.artifact_dir / grid_name)

    (out_dir / "summary.json").write_text(json.dumps(summary_info, indent=2))
    print(json.dumps(summary_info, indent=2))


if __name__ == "__main__":
    main()

