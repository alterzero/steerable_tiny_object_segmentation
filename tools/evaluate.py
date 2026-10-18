"""Score a trained run, or a folder of predictions from an external repo, with the same metrics.

    python tools/evaluate.py --run runs/E1/ours_s0 --split splits/crackseg9k_s0/test.txt
    python tools/evaluate.py --run runs/E1/ours_s0 --split ... --corrupt motion:9 --tag test_motion9
    python tools/evaluate.py --pred-dir preds/pidnet_s --split ... --out runs/E1/pidnet_s_s0

External predictions: one PNG per test image, named <image stem>.png, holding crack probability
scaled to the PNG's range: 16-bit (p * 65535, preferred) or 8-bit (p * 255). A 0/255 mask also
works, but ODS/OIS then collapse to a single threshold.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_mask, read_split  # noqa: E402
from crackseg.engine import device_of, evaluate, load_trained, write_eval  # noqa: E402
from crackseg.metrics import PerImage, summarize  # noqa: E402


def score_pred_dir(pred_dir: Path, items, thr, tol):
    per, rows = [], []
    for img_p, mask_p, src in items:
        stem = Path(img_p).stem
        pred = cv2.imread(str(pred_dir / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if pred is None:
            raise FileNotFoundError(f"missing prediction for {stem}")
        if pred.ndim == 3:
            pred = pred[..., 0]
        scale = 65535.0 if pred.dtype == np.uint16 else 255.0
        gt = read_mask(mask_p).astype(bool)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, gt.shape[::-1], interpolation=cv2.INTER_LINEAR)
        r = PerImage(pred.astype(np.float32) / scale, gt, thr, tol)
        per.append((src, r))
        rows.append({"name": stem, "source": src, "iou": r.iou, "f1": r.f1, "cldice": r.cldice,
                     "has_crack": r.has_crack})
    overall = summarize([r for _, r in per])
    by_src = {s: summarize([r for s2, r in per if s2 == s]) for s in sorted({s for s, _ in per})}
    return overall, by_src, rows


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", type=Path)
    g.add_argument("--pred-dir", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", type=Path, help="output dir (default: the run dir)")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--corrupt", help="kind:level, e.g. noise:0.05 blur:1.5 motion:9 jpeg:30 bright:0.6")
    ap.add_argument("--tol", type=int, default=None, help="pixel tolerance for ODS/OIS")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--save-pred", action="store_true")
    a = ap.parse_args()
    items = read_split(a.split)

    if a.pred_dir:
        out = a.out or a.pred_dir
        out.mkdir(parents=True, exist_ok=True)
        write_eval(out, a.tag, *score_pred_dir(a.pred_dir, items, 0.5, a.tol or 0))
    else:
        out = a.out or a.run
        out.mkdir(parents=True, exist_ok=True)
        import torch  # noqa: F401
        model, cfg = load_trained(a.run, device_of({}))
        cfg.setdefault("eval", {})
        if a.tol is not None:
            cfg["eval"]["tol"] = a.tol
        cfg["eval"]["tta"] = a.tta
        corruption = None
        if a.corrupt:
            kind, level = a.corrupt.split(":")
            corruption = (kind, float(level))
        save = out / f"pred_{a.tag}" if a.save_pred else None
        write_eval(out, a.tag, *evaluate(model, items, cfg, device_of({}), corruption, save))
    print(f"-> {out / (a.tag + '_metrics.json')}")


if __name__ == "__main__":
    main()
