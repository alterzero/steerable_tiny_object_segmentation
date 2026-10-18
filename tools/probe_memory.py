"""Measure real training memory on your GPU for every model in a matrix, and suggest settings.

    python tools/probe_memory.py configs/exp/E1_main.yaml configs/exp/E2_kernel.yaml

Runs a few AMP training steps at the configured crop with micro-batch 16, then 8, then 4, and
reports peak allocated memory and step time. A setting is suggested if the peak stays under
--budget GB (default 85% of the card, leaving room for the CUDA context and fragmentation).
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.config import load_config  # noqa: E402
from crackseg.losses import CompositeLoss  # noqa: E402
from crackseg.models import build_model  # noqa: E402


def try_batch(cfg, micro, steps=3):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg["model"]).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = CompositeLoss(cfg["loss"])
    crop = cfg["data"]["train_crop"]
    x = torch.randn(micro, 3, crop, crop, device="cuda")
    y = (torch.rand(micro, 1, crop, crop, device="cuda") > 0.97).float()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        with torch.autocast("cuda"):
            logits = model(x)
        loss, _ = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) / steps * 1e3
    peak = torch.cuda.max_memory_allocated() / 1e9
    del model, opt, x, y
    return peak, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrices", nargs="+")
    ap.add_argument("--budget", type=float, help="GB; default 85%% of total GPU memory")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    budget = a.budget or 0.85 * total
    print(f"{torch.cuda.get_device_name(0)}: {total:.1f} GB, budget {budget:.1f} GB\n")
    print(f"{'run':32s} {'b16 GB':>7s} {'b8 GB':>7s} {'b4 GB':>7s}  suggestion")
    seen = set()
    for path in a.matrices:
        m = yaml.safe_load(Path(path).read_text())
        for run in m["runs"]:
            if run.get("train", True) is False:
                continue
            cfg = load_config(m["base"], [*m.get("set", []), *run.get("set", []), "model.pretrained=false"])
            key = (str(cfg["model"]), cfg["data"]["train_crop"])
            if key in seen:
                continue
            seen.add(key)
            res, suggestion = {}, None
            for micro in (16, 8, 4):
                try:
                    res[micro] = try_batch(cfg, micro)
                except torch.OutOfMemoryError:
                    res[micro] = None
                    torch.cuda.empty_cache()
                if res[micro] and res[micro][0] < budget and suggestion is None:
                    suggestion = f"train.accum_steps={16 // micro}" if micro < 16 else "default"
            if suggestion is None:
                suggestion = "add model.checkpoint_blocks=true or lower train_crop"
            cells = [f"{res[mb][0]:7.2f}" if res[mb] else "    OOM" for mb in (16, 8, 4)]
            print(f"{m['exp'] + ':' + run['name']:32s} {' '.join(cells)}  {suggestion}")


if __name__ == "__main__":
    main()
