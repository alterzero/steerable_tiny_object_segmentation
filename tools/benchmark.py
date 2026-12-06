"""Speed and size of every model in an experiment matrix (E1, E6, E10, E13) or a single config.

    # Benchmark a full experiment matrix:
    python tools/benchmark.py --matrix configs/exp/E13_gkernels.yaml --fp16 --onnx --out results/speed_E13.csv

    # Benchmark a single model override directly:
    python tools/benchmark.py --config configs/base.yaml --set model.block=g2_g4 --fp16 --onnx

Reports parameters, GMACs (FlopCounterMode FLOPs / 2), and batch-1 latency as the median of
`--iters` timed runs after warm-up. Elementwise work inside dynamic-kernel ops is not counted in
GMACs, so treat latency as the honest cost. For TensorRT, the script prints a trtexec command
per exported ONNX file; run it on the target GPU / Jetson.
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crackseg.config import apply_override, load_config  # noqa: E402
from crackseg.models import build_model  # noqa: E402


def latency_ms(model, x, iters, warmup, half=False):
    dev = x.device
    if half:
        model, x = model.half(), x.half()
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        sync()
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            model(x)
            sync()
            ts.append((time.perf_counter() - t) * 1e3)
    if half:
        model.float()
    return statistics.median(ts)


def gmacs(model, x):
    fc = FlopCounterMode(display=False)
    with torch.inference_mode(), fc:
        model(x)
    return fc.get_total_flops() / 2e9


def onnx_latency(model, x, path: Path, iters):
    import onnxruntime as ort
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.cpu(), x.cpu(), str(path), opset_version=17, input_names=["image"],
                      output_names=["logits"], dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {"image": x.cpu().numpy()}
    for _ in range(5):
        sess.run(None, feed)
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", help="experiment matrix YAML (e.g. configs/exp/E10_deploy.yaml)")
    ap.add_argument("--config", help="single base config YAML (e.g. configs/base.yaml)")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides when using --config")
    ap.add_argument("--only", nargs="*", help="run-name prefixes to include when using --matrix")
    ap.add_argument("--size", type=int, default=416, help="square input; pad 400 -> 416 for /32 models")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--onnx", action="store_true", help="export ONNX and time onnxruntime on CPU")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/speed.csv")
    a = ap.parse_args()

    if not a.matrix and not a.config:
        ap.error("provide either --matrix <matrix.yaml> or --config <base.yaml> [--set ...]")

    if a.matrix:
        m = yaml.safe_load(Path(a.matrix).read_text())
        base_cfg = m["base"]
        run_list = [r for r in m["runs"] if not a.only or any(r["name"].startswith(o) for o in a.only)]
    else:
        base_cfg = a.config
        tag = "_".join(s.split("=")[-1] for s in a.set) if a.set else "default"
        run_list = [{"name": tag, "set": a.set}]

    dev = torch.device(a.device)
    rows = []
    for run in run_list:
        cfg = load_config(base_cfg, run.get("set", []))
        apply_override(cfg, "model.pretrained=false")
        model = build_model(cfg["model"]).to(dev).eval()
        x = torch.randn(1, 3, a.size, a.size, device=dev)
        if a.channels_last:
            model, x = model.to(memory_format=torch.channels_last), x.to(memory_format=torch.channels_last)
        row = {"name": run["name"], "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
               "gmacs": gmacs(model, x)}
        row["ms_fp32"] = latency_ms(model, x, a.iters, a.warmup)
        row["fps_fp32"] = 1e3 / row["ms_fp32"]
        if a.fp16 and dev.type == "cuda":
            row["ms_fp16"] = latency_ms(model, x, a.iters, a.warmup, half=True)
            row["fps_fp16"] = 1e3 / row["ms_fp16"]
        if a.onnx:
            path = Path(a.out).parent / "onnx" / f"{run['name']}.onnx"
            try:
                row["ms_onnx_cpu"] = onnx_latency(model, x, path, min(a.iters, 50))
                print(f"  trtexec --onnx={path} --fp16 --saveEngine={path.with_suffix('.engine')}")
            except Exception as e:  # some ops (e.g. deform_conv2d) may not export
                row["ms_onnx_cpu"] = float("nan")
                print(f"  onnx export failed for {run['name']}: {type(e).__name__}: {e}")
            model.to(dev)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
        rows.append(row)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
