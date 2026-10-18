"""YAML configs with inheritance (`_base_`) and dotted command-line overrides (`model.block=g2_ridge`)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "_base_" in cfg:
        base = load_config(path.parent / cfg.pop("_base_"))
        cfg = _merge(base, cfg)
    for ov in overrides or []:
        apply_override(cfg, ov)
    return cfg


def apply_override(cfg: dict, ov: str):
    key, _, val = ov.partition("=")
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(val)
