"""E7: score trained runs under test-time corruptions (drone/field conditions).

    python tools/robustness.py runs/E1_main --split splits/crackseg9k_s0/test.txt
    python tools/aggregate.py runs/E1_main --tag test_motion9     # one table per corruption

Each corruption is written as <run>/test_<kind><level>_metrics.json.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.data import read_split  # noqa: E402
from crackseg.engine import device_of, evaluate, load_trained, write_eval  # noqa: E402

CORRUPTIONS = [("noise", 0.03), ("noise", 0.08), ("blur", 1.0), ("blur", 2.0), ("motion", 5), ("motion", 9),
               ("jpeg", 50), ("jpeg", 20), ("bright", 0.5), ("bright", 1.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--only", nargs="*", help="run-name prefixes to include")
    a = ap.parse_args()
    items, dev = read_split(a.split), device_of({})
    for run in sorted(d for d in a.exp_dir.iterdir() if (d / "best.pt").exists()):
        if a.only and not any(run.name.startswith(o) for o in a.only):
            continue
        model, cfg = load_trained(run, dev)
        for kind, level in CORRUPTIONS:
            tag = f"test_{kind}{level:g}"
            if (run / f"{tag}_metrics.json").exists():
                continue
            write_eval(run, tag, *evaluate(model, items, cfg, dev, (kind, float(level))))
            print(run.name, tag)


if __name__ == "__main__":
    main()
