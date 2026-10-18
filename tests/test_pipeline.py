"""End to end on synthetic cracks: split -> train -> test metrics -> aggregate. About 20 s on CPU."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT, capture_output=True)


def test_smoke_pipeline(tmp_path):
    run("tools/prepare_data.py", "--synthetic", tmp_path / "data", "--out", tmp_path / "splits")
    split = tmp_path / "splits/crackseg9k_s0"
    for name, block in (("ours_s0", "g2_ridge"), ("none_s0", "none")):
        run("tools/train.py", "--config", "configs/smoke.yaml", "--set", f"data.split_dir={split}",
            f"out_dir={tmp_path / 'runs'}", "exp=smoke", f"name={name}", f"model.block={block}", "train.epochs=1")
    m = json.loads((tmp_path / "runs/smoke/ours_s0/test_metrics.json").read_text())
    assert {"miou", "ods", "ois", "cldice", "recall_thin"} <= set(m["overall"])
    run("tools/aggregate.py", tmp_path / "runs/smoke", "--ref", "ours", "--out", tmp_path / "table.md")
    assert "none" in (tmp_path / "table.md").read_text()
