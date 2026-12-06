"""Training and evaluation loops shared by every experiment."""
from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data import CrackDataset, TrainAug, read_split
from .losses import CompositeLoss
from .metrics import PerImage, summarize
from .models import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_of(cfg):
    return torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))


def run_dir(cfg) -> Path:
    if cfg.get("run_dir"):
        d = Path(cfg["run_dir"])
    else:
        name = cfg.get("name") or f"{cfg['model']['name'].replace(':', '-')}_s{cfg['seed']}"
        d = Path(cfg.get("out_dir", "runs")) / cfg.get("exp", "default") / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def pad_to_multiple(x, m=32):
    h, w = x.shape[-2:]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    return F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x, (h, w)


@torch.no_grad()
def predict(model, x, pad=32, tta=False, size=None):
    """Probability map at the input's resolution. With `size`, the network runs at size x size
    and the result is resized back, so metrics are always computed against full-res masks."""
    h0, w0 = x.shape[-2:]
    if size:
        x = F.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    xp, (h, w) = pad_to_multiple(x, pad)
    prob = torch.sigmoid(model(xp))
    if tta:
        prob = (prob + torch.sigmoid(model(xp.flip(-1))).flip(-1)) / 2
    prob = prob[..., :h, :w]
    return F.interpolate(prob, (h0, w0), mode="bilinear", align_corners=False) if size else prob


def evaluate(model, items, cfg, device, corruption=None, save_dir: Path | None = None):
    """Returns (overall metrics, per-source metrics, per-image rows)."""
    ecfg = cfg.get("eval", {})
    loader = DataLoader(CrackDataset(items, corruption=corruption), batch_size=1,
                        num_workers=cfg["data"].get("workers", 4))
    model.eval()
    per, rows = [], []
    for x, y, meta in loader:
        prob = predict(model, x.to(device), cfg["data"].get("eval_pad", 32), ecfg.get("tta", False),
                       cfg["data"].get("eval_size"))
        p = prob[0, 0].float().cpu().numpy()
        g = y[0, 0].numpy() > 0.5
        r = PerImage(p, g, ecfg.get("thr", 0.5), ecfg.get("tol", 0))
        per.append((meta["source"][0], r))
        rows.append({"name": meta["name"][0], "source": meta["source"][0], "iou": r.iou, "f1": r.f1,
                     "cldice": r.cldice, "has_crack": r.has_crack})
        if save_dir is not None:
            import cv2
            save_dir.mkdir(parents=True, exist_ok=True)
            # 16-bit so re-scoring the PNGs gives the same numbers as scoring in memory
            cv2.imwrite(str(save_dir / f"{meta['name'][0]}.png"), np.round(p * 65535).astype(np.uint16))
    overall = summarize([r for _, r in per])
    by_src = {s: summarize([r for s2, r in per if s2 == s]) for s in sorted({s for s, _ in per})}
    return overall, by_src, rows


def write_eval(out: Path, tag: str, overall, by_src, rows):
    (out / f"{tag}_metrics.json").write_text(json.dumps({"overall": overall, "by_source": by_src}, indent=2))
    with open(out / f"{tag}_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def train(cfg: dict) -> Path:
    set_seed(cfg["seed"])
    device = device_of(cfg)
    out = run_dir(cfg)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    dcfg, tcfg = cfg["data"], cfg["train"]
    split = Path(dcfg["split_dir"])
    train_items, val_items = read_split(split / "train.txt"), read_split(split / "val.txt")

    # batch_size is the effective batch; with accum_steps > 1 it is split into micro-batches
    # so a small GPU trains with the same optimiser batch (BatchNorm still sees the micro-batch).
    accum = tcfg.get("accum_steps", 1)
    if tcfg["batch_size"] % accum:
        raise ValueError("train.batch_size must be divisible by train.accum_steps")
    aug = TrainAug(dcfg["train_crop"], tuple(dcfg.get("train_scale", (0.75, 1.5))))
    loader = DataLoader(CrackDataset(train_items, aug), batch_size=tcfg["batch_size"] // accum,
                        shuffle=True, num_workers=dcfg.get("workers", 4), drop_last=True,
                        pin_memory=device.type == "cuda", persistent_workers=dcfg.get("workers", 4) > 0)
    model = build_model(cfg["model"]).to(device)
    loss_fn = CompositeLoss(cfg["loss"], cfg.get("pos_weight"))
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    steps_per_epoch = len(loader) // accum
    total = tcfg["epochs"] * steps_per_epoch
    warm = tcfg.get("warmup_epochs", 0) * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    use_amp = tcfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    torch.backends.cudnn.benchmark = True

    select = tcfg.get("select_metric", "iou_crack")
    best, log = -1.0, []
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for i, (x, y, _) in enumerate(loader):
            if i >= steps_per_epoch * accum:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(x)
            loss, _ = loss_fn(logits.float(), y, model)
            scaler.scale(loss / accum).backward()
            run_loss += loss.item()
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("clip", 5.0))
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
        row = {"epoch": epoch, "loss": run_loss / (steps_per_epoch * accum), "time": time.time() - t0}
        if device.type == "cuda":
            row["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if epoch % tcfg.get("val_every", 5) == 0 or epoch == tcfg["epochs"]:
            val, _, _ = evaluate(model, val_items, cfg, device)
            row.update({f"val_{k}": v for k, v in val.items() if k in ("iou_crack", "miou", "f1", "cldice")})
            if val[select] > best:
                best = val[select]
                torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg}, out / "best.pt")
        log.append(row)
        print(json.dumps(row))
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
    torch.save({"model": model.state_dict(), "epoch": tcfg["epochs"], "cfg": cfg}, out / "last.pt")
    return out


def load_trained(run: Path, device):
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    mcfg = dict(ckpt["cfg"]["model"], pretrained=False)
    model = build_model(mcfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt["cfg"]
