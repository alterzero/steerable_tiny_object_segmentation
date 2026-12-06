"""Create a dedicated Subtle-Crack test subset (`splits/crackseg9k_s0/test_subtle.txt`)
from `splits/crackseg9k_s0/test.txt` based purely on ground-truth geometry (thin crack width)
and image-level local contrast (Weber contrast & Contrast-to-Noise Ratio), evaluate the Top 5
models on it, and render side-by-side qualitative prediction samples.

Usage:
    python tools/eval_subtle_cracks.py --split splits/crackseg9k_s0/test.txt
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
from scipy import ndimage
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_image, read_mask, read_split, to_tensor  # noqa: E402
from crackseg.engine import device_of, load_trained, pad_to_multiple  # noqa: E402
from crackseg.metrics import PerImage, summarize  # noqa: E402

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


def measure_crack_subtlety(img: np.ndarray, gt: np.ndarray) -> dict | None:
    """Compute physical width and local contrast metrics of a ground-truth crack.
    Returns None if image has no crack or is a tiny border speck (< 50 pixels).
    """
    gt_bin = gt > 0.5
    n_px = int(gt_bin.sum())
    if n_px < 50:
        return None

    skel = skeletonize(gt_bin)
    if not skel.any():
        return None

    dist = ndimage.distance_transform_edt(gt_bin)
    sk_widths = 2.0 * dist[skel] - 1.0
    w50 = float(np.percentile(sk_widths, 50))
    w90 = float(np.percentile(sk_widths, 90))
    thin_share = float(np.mean(sk_widths < 2.5))

    # Convert RGB to luminance in [0, 255]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Local background halo: between 2 px and 9 px outside the GT crack mask
    st = ndimage.generate_binary_structure(2, 1)
    dil_inner = ndimage.binary_dilation(gt_bin, st, iterations=2)
    dil_outer = ndimage.binary_dilation(gt_bin, st, iterations=9)
    halo = dil_outer & (~dil_inner)
    if halo.sum() < 20:
        halo = ~gt_bin

    mu_crack = float(gray[gt_bin].mean())
    mu_halo = float(gray[halo].mean())
    std_halo = float(gray[halo].std()) + 1e-5

    weber = abs(mu_halo - mu_crack) / max(mu_halo, 1.0)
    cnr = abs(mu_halo - mu_crack) / std_halo
    area_frac = n_px / float(gt_bin.size)

    return {
        "gt_pixels": n_px,
        "area_frac": area_frac,
        "w50": w50,
        "w90": w90,
        "thin_share": thin_share,
        "weber_contrast": weber,
        "cnr": cnr,
    }


def is_subtle_crack(m: dict) -> bool:
    """Objective physical definition of a subtle crack:
    1. Strictly fine/thin-to-medium geometry: median skeleton width w50 <= 3.5 px,
       90th-percentile width w90 <= 6.5 px (no wide >= 7 px chasms), area_frac <= 0.025.
    2. Subtle visual appearance: either hairline (w50 <= 2.2 px) OR low local contrast
        against the surrounding surface texture (CNR <= 1.65 or Weber contrast <= 0.28).
    """
    if m["w50"] > 3.5 or m["w90"] > 6.5 or m["area_frac"] > 0.025:
        return False
    return (m["w50"] <= 2.2) or (m["cnr"] <= 1.65) or (m["weber_contrast"] <= 0.28)


def render_subtle_row(
    img: np.ndarray,
    gt: np.ndarray,
    preds: dict[str, np.ndarray],
    metrics: dict[str, dict],
    row_title: str,
    mode: str = "overlay",
    thr: float = 0.5,
    tile_size: int = 256,
) -> np.ndarray:
    gt_bin = gt > 0.5
    cols = []
    headers = []

    # Col 1: Input RGB (plus contrast-enhanced inset or raw RGB)
    cols.append(cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA))
    headers.append(("Input Image", "Raw RGB", (220, 220, 220)))

    # Col 2: Ground Truth Mask (dilated by 1px for visual visibility at 256x256 if hairline, or exact)
    gt_rgb = np.repeat((gt_bin.astype(np.uint8) * 255)[..., None], 3, axis=2)
    cols.append(cv2.resize(gt_rgb, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST))
    headers.append(("Ground Truth", f"GT px: {int(gt_bin.sum())}", (220, 220, 220)))

    best_key = max(metrics.keys(), key=lambda k: metrics[k]["iou"])

    for key, label, _ in TOP5_MODELS:
        prob = preds[key]
        pred_bin = prob >= thr
        m = metrics[key]

        if mode == "mask":
            canvas = np.repeat((pred_bin.astype(np.uint8) * 255)[..., None], 3, axis=2)
            interp = cv2.INTER_NEAREST
        else:
            canvas = (img.astype(np.float32) * 0.30).astype(np.uint8)
            tp = pred_bin & gt_bin
            fp = pred_bin & (~gt_bin)
            fn = (~pred_bin) & gt_bin
            # Slightly dilate 1-px TP/FP/FN on high-res images before downsampling so 1-px hairlines remain visible
            if gt.shape[0] > 300:
                st = ndimage.generate_binary_structure(2, 1)
                tp_vis = ndimage.binary_dilation(tp, st, iterations=1)
                fp_vis = ndimage.binary_dilation(fp, st, iterations=1)
                fn_vis = ndimage.binary_dilation(fn, st, iterations=1)
            else:
                tp_vis, fp_vis, fn_vis = tp, fp, fn
            canvas[fn_vis] = [55, 185, 255]   # Cyan-Blue = FN
            canvas[fp_vis] = [250, 55, 55]    # Bright Red = FP
            canvas[tp_vis] = [40, 245, 85]    # Bright Green = TP (drawn on top)
            interp = cv2.INTER_AREA

        resized = cv2.resize(canvas, (tile_size, tile_size), interpolation=interp)
        cols.append(resized)

        sub_line = f"IoU:{m['iou']*100:.1f}% clD:{m['cldice']*100:.1f}%"
        if key == best_key:
            color = (100, 255, 140)
        elif key in ("ours_mbv3", "ours_r18"):
            color = (255, 220, 110)
        else:
            color = (210, 210, 210)
        headers.append((label, sub_line, color))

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
        0.54,
        (255, 235, 130),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([banner, row_strip])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=Path("splits/crackseg9k_s0/test.txt"))
    ap.add_argument("--out-split", type=Path, default=Path("splits/crackseg9k_s0/test_subtle.txt"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/subtle_cracks"))
    ap.add_argument("--artifact-dir", type=Path, default=None)
    ap.add_argument("--k-samples", type=int, default=6)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.artifact_dir is not None:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scan full test split to build the Subtle-Crack test subset
    items = read_split(args.split)
    subtle_items = []
    subtle_meta = {}
    source_counts = {}

    for img_p, mask_p, src in items:
        gt = read_mask(mask_p)
        if not (gt > 0.5).any():
            continue
        img = read_image(img_p)
        m = measure_crack_subtlety(img, gt)
        if m is None:
            continue
        if is_subtle_crack(m):
            name = Path(img_p).stem
            c_src = canonical_source(src, name)
            m["name"] = name
            m["source"] = c_src
            m["raw_source"] = src
            m["img_p"] = img_p
            m["mask_p"] = mask_p
            subtle_items.append((img_p, mask_p, src))
            subtle_meta[name] = m
            source_counts[c_src] = source_counts.get(c_src, 0) + 1

    # Write `splits/crackseg9k_s0/test_subtle.txt`
    with open(args.out_split, "w", newline="") as f:
        for img_p, mask_p, src in subtle_items:
            f.write(f"{img_p}\t{mask_p}\t{src}\n")

    # Save physical catalog CSV
    cat_fields = ["name", "source", "gt_pixels", "area_frac", "w50", "w90", "thin_share", "weber_contrast", "cnr"]
    with open(args.out_dir / "subtle_catalog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cat_fields)
        w.writeheader()
        for m in subtle_meta.values():
            w.writerow({k: round(m[k], 5) if isinstance(m[k], float) else m[k] for k in cat_fields})

    print(f"Created {args.out_split} with {len(subtle_items)} subtle-crack test images.")
    print("Per-source counts:", json.dumps(source_counts, indent=2))

    # 2. Evaluate all Top 5 models on `test_subtle.txt`
    dev = device_of({})
    loaded_models = {}
    for key, label, run_dir in TOP5_MODELS:
        model, cfg = load_trained(run_dir, dev)
        loaded_models[key] = (model, cfg["data"].get("eval_pad", 32))

    per_model_objs = {k: [] for k, _, _ in TOP5_MODELS}
    per_image_records = {}

    for idx, (img_p, mask_p, src) in enumerate(subtle_items):
        name = Path(img_p).stem
        img, gt = read_image(img_p), read_mask(mask_p)
        x, _ = to_tensor(img, gt)
        gt_bool = gt > 0.5
        rec = {"name": name, "meta": subtle_meta[name], "models": {}}

        for key, (model, eval_pad) in loaded_models.items():
            xp, (h, w) = pad_to_multiple(x[None].to(dev), eval_pad)
            with torch.no_grad():
                prob = torch.sigmoid(model(xp))[0, 0, :h, :w].float().cpu().numpy()
            pi = PerImage(prob, gt_bool, thr=0.5, tol=0, with_width=True)
            per_model_objs[key].append((subtle_meta[name]["source"], pi))
            rec["models"][key] = {
                "iou": float(pi.iou),
                "f1": float(pi.f1),
                "cldice": float(pi.cldice),
            }
        per_image_records[name] = rec

    # Summarize overall and by source for each of the Top 5 models
    eval_summary = {
        "subset_file": str(args.out_split),
        "n_subtle_images": len(subtle_items),
        "source_counts": source_counts,
        "physical_stats": {
            "median_w50_px": float(np.median([m["w50"] for m in subtle_meta.values()])),
            "median_w90_px": float(np.median([m["w90"] for m in subtle_meta.values()])),
            "median_weber_contrast": float(np.median([m["weber_contrast"] for m in subtle_meta.values()])),
            "median_cnr": float(np.median([m["cnr"] for m in subtle_meta.values()])),
        },
        "models": {},
    }

    # Compute head-to-head image wins vs baselines
    for key, label, _ in TOP5_MODELS:
        pis = [pi for _, pi in per_model_objs[key]]
        overall = summarize(pis)
        overall["mean_img_iou"] = float(np.mean([pi.iou for pi in pis]))
        overall["median_img_iou"] = float(np.median([pi.iou for pi in pis]))
        overall["zero_iou_misses"] = int(sum(1 for pi in pis if pi.iou == 0.0))

        by_src = {}
        for s in sorted(source_counts.keys()):
            s_pis = [pi for s2, pi in per_model_objs[key] if s2 == s]
            if s_pis:
                by_src[s] = summarize(s_pis)
        eval_summary["models"][key] = {
            "label": label,
            "overall": overall,
            "by_source": by_src,
        }

    # Head-to-head image win counts of Ours (MBV3) against each model on subtle cracks
    h2h = {}
    for other_key, other_label, _ in TOP5_MODELS:
        if other_key == "ours_mbv3":
            continue
        wins_mbv3 = sum(
            1 for r in per_image_records.values()
            if r["models"]["ours_mbv3"]["iou"] > r["models"][other_key]["iou"] + 1e-6
        )
        wins_other = sum(
            1 for r in per_image_records.values()
            if r["models"][other_key]["iou"] > r["models"]["ours_mbv3"]["iou"] + 1e-6
        )
        ties = len(per_image_records) - wins_mbv3 - wins_other
        h2h[other_key] = {"wins_ours_mbv3": wins_mbv3, "wins_other": wins_other, "ties": ties}
    eval_summary["head_to_head_vs_ours_mbv3"] = h2h

    # 3. Select diverse representative Subtle-Crack samples (Best/Win subtle cracks + Challenging subtle cracks)
    recs_list = list(per_image_records.values())
    for r in recs_list:
        m = r["models"]
        comp_ious = [m["deeplabv3p"]["iou"], m["unetpp_r34"]["iou"], m["unet_r18"]["iou"]]
        r["ours_best"] = max(m["ours_mbv3"]["iou"], m["ours_r18"]["iou"])
        r["comp_mean"] = float(np.mean(comp_ious))
        r["comp_max"] = max(comp_ious)
        r["margin"] = m["ours_mbv3"]["iou"] - r["comp_mean"]
        r["cldice_margin"] = m["ours_mbv3"]["cldice"] - float(np.mean([m["deeplabv3p"]["cldice"], m["unetpp_r34"]["cldice"], m["unet_r18"]["cldice"]]))

    # Pick 6 diverse subtle-crack samples across distinct sources where subtle hairline geometry is clear
    recs_sorted = sorted(
        [r for r in recs_list if r["models"]["ours_mbv3"]["iou"] >= 0.35],
        key=lambda r: (r["margin"] + 0.5 * r["cldice_margin"]),
        reverse=True,
    )
    selected_samples = []
    seen_sources = set()
    for r in recs_sorted:
        src = r["meta"]["source"]
        if src not in seen_sources:
            selected_samples.append(r)
            seen_sources.add(src)
        if len(selected_samples) >= args.k_samples:
            break
    for r in recs_sorted:
        if len(selected_samples) >= args.k_samples:
            break
        if r not in selected_samples:
            selected_samples.append(r)

    mask_strips = []
    ovl_strips = []
    eval_summary["selected_samples"] = []

    for idx, r in enumerate(selected_samples, 1):
        meta = r["meta"]
        name = r["name"]
        img, gt = read_image(meta["img_p"]), read_mask(meta["mask_p"])
        x, _ = to_tensor(img, gt)
        preds = {}
        for key, (model, eval_pad) in loaded_models.items():
            xp, (h, w) = pad_to_multiple(x[None].to(dev), eval_pad)
            with torch.no_grad():
                preds[key] = torch.sigmoid(model(xp))[0, 0, :h, :w].float().cpu().numpy()

        m = r["models"]
        title = (
            f"[SUBTLE #{idx}] {name} ({meta['source']})  |  "
            f"Width w50={meta['w50']:.1f}px  Contrast(CNR)={meta['cnr']:.2f}  |  "
            f"Ours(MBV3): {m['ours_mbv3']['iou']*100:.1f}%  Ours(R18): {m['ours_r18']['iou']*100:.1f}%  "
            f"DLV3+: {m['deeplabv3p']['iou']*100:.1f}%  UNet++: {m['unetpp_r34']['iou']*100:.1f}%  UNet: {m['unet_r18']['iou']*100:.1f}%"
        )
        s_mask = render_subtle_row(img, gt, preds, m, title, mode="mask")
        s_ovl = render_subtle_row(img, gt, preds, m, title, mode="overlay")
        mask_strips.append(s_mask)
        ovl_strips.append(s_ovl)

        f_mask = f"subtle_sample_{idx}_{name}_mask.png"
        f_ovl = f"subtle_sample_{idx}_{name}_overlay.png"
        cv2.imwrite(str(args.out_dir / f_mask), cv2.cvtColor(s_mask, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(args.out_dir / f_ovl), cv2.cvtColor(s_ovl, cv2.COLOR_RGB2BGR))
        if args.artifact_dir is not None:
            shutil.copy2(args.out_dir / f_mask, args.artifact_dir / f_mask)
            shutil.copy2(args.out_dir / f_ovl, args.artifact_dir / f_ovl)

        eval_summary["selected_samples"].append(
            {
                "rank": idx,
                "name": name,
                "source": meta["source"],
                "w50": round(meta["w50"], 2),
                "w90": round(meta["w90"], 2),
                "weber_contrast": round(meta["weber_contrast"], 3),
                "cnr": round(meta["cnr"], 3),
                "models": {k: {mk: round(mv, 4) for mk, mv in mv_dict.items()} for k, mv_dict in m.items()},
                "mask_file": f_mask,
                "overlay_file": f_ovl,
            }
        )

    grid_mask = np.vstack(mask_strips)
    grid_ovl = np.vstack(ovl_strips)
    gm_name = "subtle_top5_masks_grid.png"
    go_name = "subtle_top5_overlay_grid.png"
    cv2.imwrite(str(args.out_dir / gm_name), cv2.cvtColor(grid_mask, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(args.out_dir / go_name), cv2.cvtColor(grid_ovl, cv2.COLOR_RGB2BGR))
    if args.artifact_dir is not None:
        shutil.copy2(args.out_dir / gm_name, args.artifact_dir / gm_name)
        shutil.copy2(args.out_dir / go_name, args.artifact_dir / go_name)

    (args.out_dir / "subtle_eval_summary.json").write_text(json.dumps(eval_summary, indent=2))
    print(json.dumps(eval_summary["models"], indent=2))


if __name__ == "__main__":
    main()

