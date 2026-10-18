"""Index CrackSeg9k, infer each image's source, and write stratified split files.

    python tools/prepare_data.py --images data/crackseg9k/Images --masks data/crackseg9k/Masks \
        --out splits --seeds 0 --loso
    python tools/prepare_data.py --synthetic data/synth --out splits      # smoke-test data

Writes splits/crackseg9k_s{seed}/{train,val,test}.txt (90/5/5 per source) and, with --loso,
splits/loso_{SOURCE}/ (that source is test only). Check the printed source counts against the
paper; if they don't match, pass --source-map with regex rules.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import index_pairs, make_synthetic_dataset, read_mask, stratified_split, write_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--masks")
    ap.add_argument("--synthetic", help="create a small synthetic dataset here and use it")
    ap.add_argument("--source-map", help="YAML {regex: source_name}")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--loso", action="store_true", help="also write leave-one-source-out splits")
    a = ap.parse_args()

    if a.synthetic:
        root = make_synthetic_dataset(Path(a.synthetic))
        a.images, a.masks = root / "images", root / "masks"
    smap = yaml.safe_load(Path(a.source_map).read_text()) if a.source_map else None
    pairs = index_pairs(Path(a.images), Path(a.masks), smap)
    if not pairs:
        sys.exit("no image/mask pairs found (masks are matched to images by file stem)")
    counts = Counter(s for _, _, s in pairs)
    empty = Counter(s for _, m, s in pairs if read_mask(m).sum() == 0)
    print(f"{len(pairs)} pairs")
    for s, n in counts.most_common():
        print(f"  {s:20s} {n:5d}   empty masks: {empty.get(s, 0)}")

    out = Path(a.out)
    for seed in a.seeds:
        tr, va, te = stratified_split(pairs, seed=seed)
        d = out / f"crackseg9k_s{seed}"
        for name, items in (("train", tr), ("val", va), ("test", te)):
            write_split(d / f"{name}.txt", items)
        print(f"seed {seed}: train {len(tr)}  val {len(va)}  test {len(te)}  -> {d}")
    if a.loso:
        for src in counts:
            tr, va, te = stratified_split(pairs, seed=0, holdout=src)
            d = out / f"loso_{src}"
            for name, items in (("train", tr), ("val", va), ("test", te)):
                write_split(d / f"{name}.txt", items)
        print(f"wrote {len(counts)} leave-one-source-out splits")


if __name__ == "__main__":
    main()
