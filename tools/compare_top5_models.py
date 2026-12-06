"""Generate side-by-side predicted masks for the Top 5 models on cracked test images
where our model clearly wins vs. clearly loses against the top baselines.

Top 5 models (from Table 4 / E1_main):
  1. SteerCrackNet-MBV3 (ours_mbv3_s0)      - 59.1% IoU
  2. SteerCrackNet-R18  (ours_r18_s0)       - 57.6% IoU
  3. DeepLabV3+ (MBV2)  (deeplabv3p_mbv2_s0)- 56.9% IoU
  4. U-Net++ (R34)      (unetpp_r34_s0)     - 56.9% IoU
  5. U-Net (R18)        (unet_r18_s0)       - 56.7% IoU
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_image, read_mask, read_split, to_tensor  # noqa: E402
from crackseg.engine import device_of, load_trained, pad_to_multiple  # noqa: E402

TOP5_MODELS = [
    ("ours_mbv3", "Ours (MBV3)", Path("runs/E1_main/ours_mbv3_s0")),
    ("ours_r18", "Ours (R18)", Path("runs/E1_main/ours_r18_s0")),
    ("deeplabv3p", "DeepLabV3+", Path("runs/E1_main/deeplabv3p_mbv2_s0")),
    ("unetpp_r34", "U-Net++ (R34)", Path("runs/E1_main/unetpp_r34_s0")),
    ("unet_r18", "U-Net (R18)", Path("runs/E1_main/unet_r18_s0")),
]

SOURCE_MAP = {
    "a": "Volker",
    "b": "Rissbilder",
    "c": "DeepCrack",
    "d": "GAPS384",
    "e": "Eugen_Miller",
    "f": "CrackTree200",
    "g": "CERTH",
    "h": "Masonry",
    "CFD": "CFD",
    "CRACK500": "CRACK500",
    "cracktree200": "CrackTree200",
    "DeepCrack": "DeepCrack",
    "GAPS384": "GAPS384",
    "Rissbilder": "Rissbilder",
    "Ceramic": "Ceramic",
    "Volker": "Volker",
}


def canonical_source(src: str, name: str) -> str:
    if src in SOURCE_MAP:
        return SOURCE_MAP[src]
    prefix = name.split("_")[0]
    return SOURCE_MAP.get(prefix, src)


def load_per_image_metrics() -> dict[str, dict]:
    """Load per-image IoU, F1, clDice across all 5 models for cracked images only."""
    by_image: dict[str, dict] = {}
    for key, label, run_dir in TOP5_MODELS:
        csv_path = run_dir / "test_per_image.csv"
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                if str(row["has_crack"]).lower() != "true":
                    continue
                name = row["name"]
                entry = by_image.setdefault(
                    name,
                    {
                        "name": name,
                        "source": canonical_source(row["source"], name),
                        "models": {},
                    },
                )
                entry["models"][key] = {
                    "iou": float(row["iou"]),
                    "f1": float(row["f1"]),
                    "cldice": float(row["cldice"]),
                }
    # Filter to images present in all 5 models
    complete = {k: v for k, v in by_image.items() if len(v["models"]) == len(TOP5_MODELS)}
    for v in complete.values():
        m = v["models"]
        ours_best = max(m["ours_mbv3"]["iou"], m["ours_r18"]["iou"])
        ours_mbv3 = m["ours_mbv3"]["iou"]
        ours_r18 = m["ours_r18"]["iou"]
        comp_ious = [m["deeplabv3p"]["iou"], m["unetpp_r34"]["iou"], m["unet_r18"]["iou"]]
        comp_max = max(comp_ious)
        comp_mean = float(np.mean(comp_ious))
        comp_min = min(comp_ious)

        # Clear win score: BOTH Ours (MBV3) and Ours (R18) beat the BEST competitor
        v["win_margin_vs_max"] = ours_mbv3 - comp_max
        v["win_margin_vs_mean"] = ours_mbv3 - comp_mean
        v["both_ours_win_margin"] = min(ours_mbv3, ours_r18) - comp_max

        # Clear loss score: Competitors beat BOTH Ours (MBV3) and Ours (R18)
        v["loss_margin_vs_mean"] = comp_mean - max(ours_mbv3, ours_r18)
        v["loss_margin_vs_min"] = comp_min - max(ours_mbv3, ours_r18)
        v["comp_mean"] = comp_mean
        v["comp_max"] = comp_max
        v["comp_min"] = comp_min
    return complete


def select_wins_and_losses(items_dict: dict[str, dict], k: int = 5) -> tuple[list[dict], list[dict]]:
    all_items = list(items_dict.values())

    # --- 1. CLEAR WINS ---
    # Both Ours (MBV3) and Ours (R18) clearly beat the best competitor
    win_candidates = [
        it for it in all_items
        if it["models"]["ours_mbv3"]["iou"] >= 0.55
        and it["both_ours_win_margin"] >= 0.08
    ]
    win_candidates.sort(key=lambda it: it["win_margin_vs_mean"], reverse=True)

    wins = []
    seen_src = set()
    for it in win_candidates:
        if it["source"] not in seen_src:
            wins.append(it)
            seen_src.add(it["source"])
        if len(wins) >= k:
            break
    for it in win_candidates:
        if len(wins) >= k:
            break
        if it not in wins:
            wins.append(it)
    wins.sort(key=lambda it: it["win_margin_vs_mean"], reverse=True)

    # --- 2. CLEAR LOSSES ---
    # Competitors genuinely succeed (comp_mean >= 0.35) and beat BOTH Ours (MBV3) and Ours (R18)
    loss_candidates = [
        it for it in all_items
        if it["comp_mean"] >= 0.35 and it["loss_margin_vs_min"] > 0.02
    ]
    loss_candidates.sort(key=lambda it: it["loss_margin_vs_mean"], reverse=True)

    losses = []
    seen_src = set()
    for it in loss_candidates:
        if it["source"] not in seen_src:
            losses.append(it)
            seen_src.add(it["source"])
        if len(losses) >= k:
            break
    for it in loss_candidates:
        if len(losses) >= k:
            break
        if it not in losses:
            losses.append(it)
    losses.sort(key=lambda it: it["loss_margin_vs_mean"], reverse=True)

    return wins, losses


def render_top5_row(
    img: np.ndarray,
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    metrics: dict[str, dict],
    row_title: str,
    mode: str = "mask",  # "mask" (pure binary white-on-black) or "overlay" (TP/FP/FN color-coded)
    thr: float = 0.5,
    tile_size: int = 256,
) -> np.ndarray:
    gt_bin = gt > 0.5

    cols = []
    headers = []

    # Col 1: Input RGB
    cols.append(cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA))
    headers.append(("Input Image", "", (220, 220, 220)))

    # Col 2: Ground Truth Mask
    gt_rgb = np.repeat((gt_bin.astype(np.uint8) * 255)[..., None], 3, axis=2)
    cols.append(cv2.resize(gt_rgb, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST))
    gt_px = int(gt_bin.sum())
    headers.append(("Ground Truth", f"GT px: {gt_px}", (220, 220, 220)))

    # Determine best model IoU on this image for highlighting
    best_key = max(metrics.keys(), key=lambda k: metrics[k]["iou"])

    for key, label, _ in TOP5_MODELS:
        prob = preds[key]
        pred_bin = prob >= thr
        m = metrics[key]

        if mode == "mask":
            # Pure binary predicted mask (white on black)
            canvas = np.repeat((pred_bin.astype(np.uint8) * 255)[..., None], 3, axis=2)
            interp = cv2.INTER_NEAREST
        else:
            # Color-coded TP / FP / FN overlay on dimmed RGB image
            canvas = (img.astype(np.float32) * 0.30).astype(np.uint8)
            tp = pred_bin & gt_bin
            fp = pred_bin & (~gt_bin)
            fn = (~pred_bin) & gt_bin
            canvas[tp] = [40, 240, 80]    # Bright Green = TP
            canvas[fp] = [250, 55, 55]    # Bright Red   = FP
            canvas[fn] = [55, 185, 255]   # Cyan-Blue    = FN
            interp = cv2.INTER_AREA

        resized = cv2.resize(canvas, (tile_size, tile_size), interpolation=interp)
        cols.append(resized)

        sub_line = f"IoU:{m['iou']*100:.1f}% clD:{m['cldice']*100:.1f}%"
        if key == best_key:
            color = (100, 255, 140)  # Highlight winner in green
        elif key in ("ours_mbv3", "ours_r18"):
            color = (255, 220, 110)  # Warm gold for our models
        else:
            color = (210, 210, 210)
        headers.append((label, sub_line, color))

    # Stack headers + tiles
    tiles = []
    for tile_img, (h_line1, h_line2, h_color) in zip(cols, headers):
        hdr_h = 44
        hdr = np.full((hdr_h, tile_size, 3), 34, dtype=np.uint8)
        cv2.putText(hdr, h_line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, h_color, 1, cv2.LINE_AA)
        if h_line2:
            cv2.putText(hdr, h_line2, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.44, h_color, 1, cv2.LINE_AA)
        t = np.vstack([hdr, tile_img])
        t = cv2.copyMakeBorder(t, 0, 2, 1, 1, cv2.BORDER_CONSTANT, value=(75, 75, 75))
        tiles.append(t)

    row_strip = np.hstack(tiles)
    banner_h = 34
    banner = np.full((banner_h, row_strip.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(
        banner,
        row_title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 235, 130),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([banner, row_strip])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=Path("splits/crackseg9k_s0/test.txt"))
    ap.add_argument("--k", type=int, default=5, help="Number of Clear Win and Clear Loss samples")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out-dir", type=Path, default=Path("results/qualitative_top5"))
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()

    complete = load_per_image_metrics()
    wins, losses = select_wins_and_losses(complete, k=args.k)

    split_items = read_split(args.split)
    by_name = {Path(img_p).stem: (img_p, mask_p, src) for img_p, mask_p, src in split_items}

    dev = device_of({})
    loaded_models = {}
    for key, label, run_dir in TOP5_MODELS:
        model, cfg = load_trained(run_dir, dev)
        loaded_models[key] = (model, cfg["data"].get("eval_pad", 32))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.artifact_dir is not None:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)

    summary = {"clear_wins": [], "clear_losses": []}

    for group_tag, group_items in [("clear_wins", wins), ("clear_losses", losses)]:
        mask_strips = []
        overlay_strips = []

        for idx, item in enumerate(group_items, 1):
            name = item["name"]
            img_p, mask_p, _ = by_name[name]
            img, gt = read_image(img_p), read_mask(mask_p)
            x, _ = to_tensor(img, gt)

            preds = {}
            for key, (model, eval_pad) in loaded_models.items():
                xp, (h, w) = pad_to_multiple(x[None].to(dev), eval_pad)
                with torch.no_grad():
                    prob = torch.sigmoid(model(xp))[0, 0, :h, :w].cpu().numpy()
                preds[key] = prob

            m = item["models"]
            if group_tag == "clear_wins":
                delta_str = f"+{item['win_margin_vs_mean']*100:.1f} pp IoU vs Baselines Mean (+{item['win_margin_vs_max']*100:.1f} pp vs Best Baseline)"
                prefix = f"[WIN #{idx}]"
            else:
                delta_str = f"-{item['loss_margin_vs_mean']*100:.1f} pp IoU vs Baselines Mean"
                prefix = f"[LOSS #{idx}]"

            row_title = (
                f"{prefix} {name} ({item['source']})  |  {delta_str}  |  "
                f"Ours(MBV3): {m['ours_mbv3']['iou']*100:.1f}%  Ours(R18): {m['ours_r18']['iou']*100:.1f}%  "
                f"DLV3+: {m['deeplabv3p']['iou']*100:.1f}%  UNet++: {m['unetpp_r34']['iou']*100:.1f}%  UNet: {m['unet_r18']['iou']*100:.1f}%"
            )

            strip_mask = render_top5_row(img, gt, preds, m, row_title, mode="mask", thr=args.thr)
            strip_ovl = render_top5_row(img, gt, preds, m, row_title, mode="overlay", thr=args.thr)

            mask_strips.append(strip_mask)
            overlay_strips.append(strip_ovl)

            indiv_mask_name = f"top5_{group_tag}_{idx}_{name}_mask.png"
            indiv_ovl_name = f"top5_{group_tag}_{idx}_{name}_overlay.png"
            cv2.imwrite(str(args.out_dir / indiv_mask_name), cv2.cvtColor(strip_mask, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(args.out_dir / indiv_ovl_name), cv2.cvtColor(strip_ovl, cv2.COLOR_RGB2BGR))
            if args.artifact_dir is not None:
                shutil.copy2(args.out_dir / indiv_mask_name, args.artifact_dir / indiv_mask_name)
                shutil.copy2(args.out_dir / indiv_ovl_name, args.artifact_dir / indiv_ovl_name)

            summary[group_tag].append(
                {
                    "rank": idx,
                    "name": name,
                    "source": item["source"],
                    "gt_pixels": int((gt > 0.5).sum()),
                    "win_margin_vs_mean": round(item["win_margin_vs_mean"], 4),
                    "win_margin_vs_max": round(item["win_margin_vs_max"], 4),
                    "loss_margin_vs_mean": round(item["loss_margin_vs_mean"], 4),
                    "models": {
                        k: {mk: round(mv, 4) for mk, mv in v.items()}
                        for k, v in m.items()
                    },
                    "mask_file": indiv_mask_name,
                    "overlay_file": indiv_ovl_name,
                }
            )

        grid_mask = np.vstack(mask_strips)
        grid_ovl = np.vstack(overlay_strips)
        grid_mask_name = f"top5_{group_tag}_masks_grid.png"
        grid_ovl_name = f"top5_{group_tag}_overlay_grid.png"
        cv2.imwrite(str(args.out_dir / grid_mask_name), cv2.cvtColor(grid_mask, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(args.out_dir / grid_ovl_name), cv2.cvtColor(grid_ovl, cv2.COLOR_RGB2BGR))
        if args.artifact_dir is not None:
            shutil.copy2(args.out_dir / grid_mask_name, args.artifact_dir / grid_mask_name)
            shutil.copy2(args.out_dir / grid_ovl_name, args.artifact_dir / grid_ovl_name)

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
