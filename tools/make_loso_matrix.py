"""E8: build the leave-one-source-out matrix from the splits/loso_* folders written by prepare_data.py --loso.

    python tools/make_loso_matrix.py --splits splits --out configs/exp/E8_loso.yaml
    python tools/run_matrix.py configs/exp/E8_loso.yaml
"""
import argparse
from pathlib import Path

import yaml

MODELS = {"ours": [], "none": ["model.block=none"], "unet_r18": ["model.name=smp:Unet:resnet18"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="configs/exp/E8_loso.yaml")
    ap.add_argument("--skip", nargs="*", default=[], help="sources to leave out, e.g. ones with only empty masks")
    a = ap.parse_args()
    sources = sorted(d.name[len("loso_"):] for d in Path(a.splits).glob("loso_*") if d.is_dir())
    sources = [s for s in sources if s not in a.skip]
    runs = [{"name": f"{m}__{s}", "source": s, "set": sets} for s in sources for m, sets in MODELS.items()]
    matrix = {"exp": "E8_loso", "base": "configs/base.yaml", "seeds": [0],
              "split_pattern": a.splits + "/loso_{source}", "runs": runs}
    Path(a.out).write_text(yaml.safe_dump(matrix, sort_keys=False))
    print(f"{len(runs)} runs over {len(sources)} held-out sources -> {a.out}")


if __name__ == "__main__":
    main()
