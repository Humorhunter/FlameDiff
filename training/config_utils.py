"""Minimal YAML config loader with dot-notation CLI overrides and device/AMP helpers."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
import yaml


def _parse_scalar(text: str) -> Any:
    val = yaml.safe_load(text)
    return val


def load_config(config_path: str | Path, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in {path}")
    cfg = copy.deepcopy(cfg)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected key=value")
        key, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid override key in {item!r}")
        node = cfg
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = {}
            node = node[p]
        val = _parse_scalar(raw_val)
        # Allow comma-separated shorthand for data.fields or data.holdout_cases
        if parts[-1] in ("fields", "holdout_cases") and isinstance(val, str):
            val = [s.strip() for s in val.split(",") if s.strip()]
        node[parts[-1]] = val

    # Resolve ${exp_name} interpolation in log_dir
    exp_name = str(cfg.get("exp_name", "flamediff_uncond"))
    if isinstance(cfg.get("log_dir"), str):
        cfg["log_dir"] = cfg["log_dir"].replace("${exp_name}", exp_name)
    return cfg


def seed_everything(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str = "auto") -> torch.device:
    s = str(spec).lower()
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def cuda_amp_config(device: torch.device) -> Tuple[bool, torch.dtype, torch.amp.GradScaler]:
    """Safe AMP: native bf16 on Ampere+ (cc>=8), native fp16+GradScaler on Volta/Turing, off on MPS/CPU."""
    if device.type != "cuda":
        return False, torch.float32, torch.amp.GradScaler("cuda", enabled=False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cc_major = torch.cuda.get_device_capability(device)[0]
    amp_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    return True, amp_dtype, scaler
