"""Configuration loading with an optional fast 'quick' mode for CI/smoke runs."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

QUICK_OVERRIDES = {
    "data": {"n_samples": 6000},
    "cv": {"n_iter": 3},
    "evaluation": {"n_bootstrap": 100, "perm_repeats": 2, "perm_sample": 1500},
}


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, quick: bool = False) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg = copy.deepcopy(cfg)
    if quick:
        _deep_update(cfg, copy.deepcopy(QUICK_OVERRIDES))
    cfg["_root"] = str(ROOT)
    cfg["_quick"] = quick
    return cfg
