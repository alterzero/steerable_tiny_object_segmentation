"""Run (or print) every run x seed of an experiment matrix. Finished runs are skipped.

    python tools/run_matrix.py configs/exp/E2_kernel.yaml                 # run sequentially
    python tools/run_matrix.py configs/exp/E2_kernel.yaml --print > jobs.sh   # one command per line, for SLURM/xargs
    python tools/run_matrix.py configs/exp/E2_kernel.yaml --only g2_ridge none --seeds 0
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def commands(matrix_path, only=None, seeds=None, extra=()):
    m = yaml.safe_load(Path(matrix_path).read_text())
    seeds = seeds if seeds is not None else m.get("seeds", [0])
    out_dir = m.get("out_dir", "runs")
    for run in m["runs"]:
        if only and run["name"] not in only:
            continue
        if run.get("train", True) is False:
            continue
        for s in seeds:
            name = f"{run['name']}_s{s}"
            done = ROOT / out_dir / m["exp"] / name / "test_metrics.json"
            sets = [*m.get("set", []), *run.get("set", []), f"exp={m['exp']}", f"name={name}", f"seed={s}",
                    f"out_dir={out_dir}", *extra]
            if "split_pattern" in m:
                sets.append(f"data.split_dir={m['split_pattern'].format(seed=s, **run)}")
            cmd = [sys.executable, str(ROOT / "tools/train.py"), "--config", m["base"], "--set", *sets]
            yield done, cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides for every run")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    for done, cmd in commands(a.matrix, a.only, a.seeds, a.set):
        if done.exists():
            print(f"# done: {done.parent.name}", file=sys.stderr)
            continue
        if a.print:
            print(shlex.join(cmd))
        else:
            print(">>", shlex.join(cmd), file=sys.stderr)
            subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
