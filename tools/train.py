"""Train one model, then score it once on the test split.

    python tools/train.py --config configs/base.yaml --set model.block=g2_ridge seed=1 exp=E2 name=g2_s1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.config import load_config  # noqa: E402
from crackseg.data import read_split  # noqa: E402
from crackseg.engine import device_of, evaluate, load_trained, train, write_eval  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=50")
    ap.add_argument("--out", default=None, help="explicit output directory (optional; overrides out_dir/exp/name)")
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.out:
        cfg["run_dir"] = a.out
    out = train(cfg)
    if not a.no_test:
        device = device_of(cfg)
        model, _ = load_trained(out, device)
        items = read_split(Path(cfg["data"]["split_dir"]) / "test.txt")
        write_eval(out, "test", *evaluate(model, items, cfg, device))
        print(f"test metrics -> {out / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
