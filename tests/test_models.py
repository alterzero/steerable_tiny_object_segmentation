import pytest
import torch
import yaml

from crackseg.config import load_config
from crackseg.models import build_model

MATRICES = ["configs/exp/E10_deploy.yaml", "configs/exp/E2_kernel.yaml", "configs/exp/E4_design.yaml",
            "configs/exp/E6_arch.yaml", "configs/exp/E3_placement.yaml"]


def all_runs():
    for path in MATRICES:
        m = yaml.safe_load(open(path))
        for r in m["runs"]:
            if r.get("train", True):
                yield pytest.param(m["base"], r.get("set", []), id=f"{m['exp']}:{r['name']}")


@pytest.mark.parametrize("base,sets", list(all_runs()))
def test_every_matrix_model_builds_and_runs(base, sets):
    cfg = load_config(base, [*sets, "model.pretrained=false"])
    model = build_model(cfg["model"]).eval()
    with torch.no_grad():
        y = model(torch.randn(1, 3, 128, 160))
    assert y.shape == (1, 1, 128, 160)
