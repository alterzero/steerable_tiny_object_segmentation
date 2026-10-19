"""Turn an experiment folder into a paper table: mean ± std over seeds, speed, and significance.

    python tools/aggregate.py runs/E2_kernel --ref g2_ridge --speed results/speed_E2.csv --out results/E2.md
    python tools/aggregate.py runs/E1_main --by-source iou_crack          # per-source table
    python tools/aggregate.py runs/E1_main --tag test_motion9             # robustness rows (E7)

Significance: paired Wilcoxon signed-rank test on per-image IoU (averaged over seeds) of each
configuration against --ref. Report it with the effect size, and correct for the number of
comparisons (Holm), which this script does.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

DEFAULT_METRICS = ["miou", "iou_crack", "f1", "ods", "ois", "cldice", "recall_thin", "recall_medium", "recall_wide"]


def load(exp_dir: Path, tag: str):
    runs = defaultdict(list)
    for d in sorted(exp_dir.iterdir()):
        f = d / f"{tag}_metrics.json"
        if f.exists():
            runs[re.sub(r"_s\d+$", "", d.name)].append(d)
    return runs


def per_image(dirs, tag):
    acc = defaultdict(list)
    for d in dirs:
        with open(d / f"{tag}_per_image.csv") as f:
            for row in csv.DictReader(f):
                acc[row["name"]].append(float(row["iou"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def holm(pvals: dict):
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", type=Path)
    ap.add_argument("--tag", default="test")
    ap.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    ap.add_argument("--ref", help="config name to test the others against")
    ap.add_argument("--speed", help="CSV from tools/benchmark.py, joined on name")
    ap.add_argument("--by-source", metavar="METRIC")
    ap.add_argument("--out")
    a = ap.parse_args()

    runs = load(a.exp_dir, a.tag)
    if not runs:
        raise SystemExit(f"no {a.tag}_metrics.json under {a.exp_dir}")
    speed = {}
    if a.speed and Path(a.speed).exists():
        with open(a.speed) as f:
            speed = {r["name"]: r for r in csv.DictReader(f)}

    lines = []
    if a.by_source:
        sources = sorted({s for dirs in runs.values() for d in dirs
                          for s in json.loads((d / f"{a.tag}_metrics.json").read_text())["by_source"]})
        lines.append("| config | " + " | ".join(sources) + " |")
        lines.append("|---" * (len(sources) + 1) + "|")
        for name, dirs in runs.items():
            cells = []
            for s in sources:
                v = [json.loads((d / f"{a.tag}_metrics.json").read_text())["by_source"].get(s, {}).get(a.by_source, np.nan)
                     for d in dirs]
                cells.append(f"{100 * np.nanmean(v):.1f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    else:
        pvals, deltas = {}, {}
        if a.ref and a.ref in runs:
            ref = per_image(runs[a.ref], a.tag)
            for name, dirs in runs.items():
                if name == a.ref:
                    continue
                cur = per_image(dirs, a.tag)
                keys = sorted(set(ref) & set(cur))
                diff = np.array([ref[k] - cur[k] for k in keys])
                deltas[name] = float(diff.mean())
                pvals[name] = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            pvals = holm(pvals)
        speed_cols = ["params_M", "gmacs", "ms_fp32", "fps_fp32", "ms_fp16", "fps_fp16"] if speed else []
        speed_cols = [c for c in speed_cols if any(c in r for r in speed.values())]
        head = ["config", "seeds", *a.metrics, *speed_cols] + (["ref - config (per-img IoU)", "p (Holm)"] if pvals else [])
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|---" * len(head) + "|")
        for name, dirs in runs.items():
            ms = [json.loads((d / f"{a.tag}_metrics.json").read_text())["overall"] for d in dirs]
            cells = [name, str(len(dirs))]
            for k in a.metrics:
                v = np.array([m.get(k, np.nan) for m in ms], dtype=float) * 100
                cells.append(f"{np.nanmean(v):.2f} ± {np.nanstd(v, ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}")
            for c in speed_cols:
                v = speed.get(name, {}).get(c, "")
                cells.append(f"{float(v):.2f}" if v not in ("", None) else "-")
            if pvals:
                cells += ["ref", "-"] if name == a.ref else [f"{100 * deltas[name]:+.2f}", f"{pvals[name]:.3g}"]
            lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
