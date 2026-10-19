"""Index CrackSeg9k, infer each image's source, and write stratified split files.

    # From raw images/masks directories (random stratified split):
    python tools/prepare_data.py --images data/crackseg9k/Images --masks data/crackseg9k/Masks \
        --out splits --seeds 0 --loso

    # From a dataset directory with existing train.txt / test.txt split files:
    python tools/prepare_data.py --dataset-dir dataset --out splits --val-ratio 0.05

    # Smoke-test data:
    python tools/prepare_data.py --synthetic data/synth --out splits

Writes splits/crackseg9k_s{seed}/{train,val,test}.txt (90/5/5 per source) and, with --loso,
splits/loso_{SOURCE}/ (that source is test only). Check the printed source counts against the
paper; if they don't match, pass --source-map with regex rules.
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import index_pairs, infer_source, make_synthetic_dataset, read_mask, stratified_split, write_split  # noqa: E402


def build_from_existing_splits(dataset_dir: Path, val_ratio: float, seed: int):
    """Read existing train.txt / test.txt (one filename per line) and build split tuples."""
    img_dir = dataset_dir / "Images"
    mask_dir = dataset_dir / "Final_Masks" / "Masks"

    def _load(split_file: Path):
        names = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
        items = []
        for name in names:
            img_path = img_dir / name
            mask_path = mask_dir / name
            if img_path.exists() and mask_path.exists():
                src = infer_source(Path(name).stem)
                items.append((str(img_path), str(mask_path), src))
        return items

    train_all = _load(dataset_dir / "train.txt")
    test_items = _load(dataset_dir / "test.txt")

    # Carve out a validation set from training (stratified by source)
    rng = random.Random(seed)
    by_src: dict[str, list] = {}
    for item in train_all:
        by_src.setdefault(item[2], []).append(item)
    train_items, val_items = [], []
    for src in sorted(by_src):
        items = sorted(by_src[src])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio))
        val_items += items[:n_val]
        train_items += items[n_val:]

    return train_items, val_items, test_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--masks")
    ap.add_argument("--dataset-dir", help="dataset dir with Images/, Final_Masks/Masks/, train.txt, test.txt")
    ap.add_argument("--val-ratio", type=float, default=0.05, help="fraction of train to hold out for val (with --dataset-dir)")
    ap.add_argument("--synthetic", help="create a small synthetic dataset here and use it")
    ap.add_argument("--source-map", help="YAML {regex: source_name}")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--loso", action="store_true", help="also write leave-one-source-out splits")
    a = ap.parse_args()

    if a.dataset_dir:
        ddir = Path(a.dataset_dir)
        tr, va, te = build_from_existing_splits(ddir, a.val_ratio, a.seeds[0])
        all_items = tr + va + te
        counts = Counter(s for _, _, s in all_items)
        print(f"{len(all_items)} pairs  (train {len(tr)}, val {len(va)}, test {len(te)})")
        for s, n in counts.most_common():
            print(f"  {s:20s} {n:5d}")
        out = Path(a.out) / f"crackseg9k_s{a.seeds[0]}"
        for name, items in (("train", tr), ("val", va), ("test", te)):
            write_split(out / f"{name}.txt", items)
        print(f"-> {out}")
        return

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
