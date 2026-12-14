#!/usr/bin/env python3
"""Evaluate a Stage-1 FlameDiff autoencoder on the local dataset.

Supported checkpoints:
  - canonical legacy AE state_dict: weights/EnDecoder_new.ckpt
  - new AutoEncoderAgent checkpoint: outputs/.../autoencoder/best.pt
  - new FlameAgent checkpoint containing ae_weights + ae_config
  - old stage-2 checkpoint containing autoendecoder.*: exp/.../flame-epoch=*.ckpt

Usage:
    python eval_autoencoder.py --ckpt weights/EnDecoder_new.ckpt \
        --data-root dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256 \
        --split test --panel test9
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import FlameDiffDataset, compute_train_stats
from model.EnDeCoder import build_autoencoder
from training.config_utils import load_config, resolve_device

FIELD_UNITS = {"T": "K", "OH": "mass_fraction", "HO2": "mass_fraction"}


def _parse_pair(text: str) -> tuple[int, int]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected START,STOP")
    return int(parts[0]), int(parts[1])


def _parse_fields(text: str | None) -> tuple[str, ...] | None:
    if not text:
        return None
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _infer_ae_config(state_dict: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    if "encoder.conv1.weight" in state_dict and "encoder.proj2.bias" in state_dict:
        return {
            "arch": "legacy",
            "in_channels": int(state_dict["encoder.conv1.weight"].shape[1]),
            "latent_channels": int(state_dict["encoder.proj2.bias"].shape[0]),
            "latent_activation": "tanh",
            "output_activation": "relu",
        }
    if "encoder.stem.b3.0.weight" in state_dict and "encoder.to_latent.weight" in state_dict:
        return {
            "arch": "mscae",
            "in_channels": int(state_dict["encoder.stem.b3.0.weight"].shape[1]),
            "latent_channels": int(state_dict["encoder.to_latent.weight"].shape[0]),
            "base_channels": int(state_dict["encoder.to_latent.weight"].shape[1]) // 2,
            "latent_activation": "linear",
            "output_activation": "linear",
        }
    raise ValueError("Cannot infer autoencoder architecture from state_dict keys")


def _strip_known_prefixes(state_dict: Mapping[str, torch.Tensor]) -> tuple[Mapping[str, torch.Tensor], str]:
    keys = tuple(state_dict.keys())
    if keys and all(k.startswith("_model.") for k in keys):
        return {k[len("_model."):]: v for k, v in state_dict.items()}, "lightning"
    if keys and all(k.startswith("model.") for k in keys):
        return {k[len("model."):]: v for k, v in state_dict.items()}, "model"
    if any(k.startswith("autoendecoder.") for k in keys):
        return {
            k[len("autoendecoder."):]: v for k, v in state_dict.items()
            if k.startswith("autoendecoder.")
        }, "old_stage2"
    return state_dict, "bare"


def _load_autoencoder(path: str | Path, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not ckpt:
        raise ValueError(f"Expected a non-empty checkpoint mapping in {path}")

    ae_config: dict[str, Any] | None = None
    fields: tuple[str, ...] | None = None
    field_ranges: dict[str, tuple[float, float]] | None = None
    split_config: dict[str, Any] | None = None
    kind = "state_dict"

    if "ae_config" in ckpt and "ae_weights" in ckpt:
        ae_config = dict(ckpt["ae_config"])
        state_dict = ckpt["ae_weights"]
        fields = tuple(ckpt.get("fields", ())) or None
        field_ranges = ckpt.get("field_ranges")
        split_config = ckpt.get("split_config")
        kind = "flame_agent"
    elif "ae_config" in ckpt and "weights" in ckpt:
        ae_config = dict(ckpt["ae_config"])
        state_dict = ckpt["weights"]
        fields = tuple(ckpt.get("fields", ())) or None
        field_ranges = ckpt.get("field_ranges")
        split_config = ckpt.get("split_config")
        kind = "autoencoder_agent"
    elif "state_dict" in ckpt:
        state_dict, kind = _strip_known_prefixes(ckpt["state_dict"])
        fields = tuple(ckpt.get("fields", ())) or None
        field_ranges = ckpt.get("field_ranges")
        split_config = ckpt.get("split_config")
    else:
        state_dict, kind = _strip_known_prefixes(ckpt)

    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError(f"No tensor state_dict found in {path}")
    if not all(torch.is_tensor(v) for v in state_dict.values()):
        raise ValueError(f"Checkpoint {path} contains non-tensor state_dict values")

    if ae_config is None:
        ae_config = _infer_ae_config(state_dict)
    model = build_autoencoder(ae_config)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval().requires_grad_(False)

    if field_ranges:
        field_ranges = {
            str(k): (float(v[0]), float(v[1])) for k, v in field_ranges.items()
        }
    return {
        "model": model,
        "ae_config": ae_config,
        "fields": fields,
        "field_ranges": field_ranges,
        "split_config": split_config or {},
        "kind": kind,
    }


def _global_ranges(
    data_root: str | Path,
    fields: Sequence[str],
    holdout_cases: Sequence[str],
) -> dict[str, tuple[float, float]]:
    ds = FlameDiffDataset(
        data_root,
        fields=fields,
        split="train",
        frame_range=(0, 200),
        holdout_cases=holdout_cases,
        normalize=False,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    low = torch.full((len(fields),), float("inf"), dtype=torch.float64)
    high = torch.full((len(fields),), float("-inf"), dtype=torch.float64)
    for batch in loader:
        batch = batch.to(dtype=torch.float64)
        low = torch.minimum(low, batch.amin(dim=(0, 2, 3)))
        high = torch.maximum(high, batch.amax(dim=(0, 2, 3)))
    return {
        fn: (float(low[i]), float(high[i]))
        for i, fn in enumerate(fields)
    }


def _normalization(
    mode: str,
    ckpt_ranges: Mapping[str, Sequence[float]] | None,
    *,
    data_root: str | Path,
    fields: Sequence[str],
    train_frames: tuple[int, int],
    holdout_cases: Sequence[str],
    checkpoint_is_new: bool,
) -> tuple[dict[str, tuple[float, float]], str]:
    if mode in ("checkpoint", "auto") and ckpt_ranges:
        return (
            {k: (float(v[0]), float(v[1])) for k, v in ckpt_ranges.items()},
            "checkpoint",
        )
    if mode == "checkpoint":
        raise ValueError("Checkpoint has no field_ranges; use --range-mode train or global")

    use_global = mode == "global" or (mode == "auto" and not checkpoint_is_new)
    if use_global:
        return (
            _global_ranges(data_root, fields, holdout_cases),
            "global_all_frames",
        )

    ranges, _ = compute_train_stats(
        data_root,
        fields=fields,
        train_frames=train_frames,
        holdout_cases=holdout_cases,
    )
    return (
        {k: (float(v[0]), float(v[1])) for k, v in ranges.items()},
        "train_frames",
    )


def _ssim(prediction: torch.Tensor, target: torch.Tensor) -> float | None:
    if prediction.ndim == 3:
        prediction = prediction.unsqueeze(0)
    if target.ndim == 3:
        target = target.unsqueeze(0)
    if prediction.shape != target.shape:
        raise ValueError("SSIM inputs must have identical shapes")
    height, width = prediction.shape[-2:]
    window = min(7, height, width)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return None
    mu_pred = F.avg_pool2d(prediction, window, stride=1)
    mu_target = F.avg_pool2d(target, window, stride=1)
    pred_sq = F.avg_pool2d(prediction.square(), window, stride=1) - mu_pred.square()
    target_sq = F.avg_pool2d(target.square(), window, stride=1) - mu_target.square()
    covariance = F.avg_pool2d(prediction * target, window, stride=1) - mu_pred * mu_target
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_pred * mu_target + c1) * (2 * covariance + c2)) / (
        (mu_pred.square() + mu_target.square() + c1) * (pred_sq + target_sq + c2)
    ).clamp_min(1e-12)
    return float(score.mean().item())


def _psnr(mse: float) -> float | None:
    if mse <= 1e-30:
        return None
    return float(-10.0 * math.log10(mse))


def _nmae_pct(prediction: np.ndarray, target: np.ndarray) -> float:
    denom = float(np.abs(target).sum())
    return float(100.0 * np.abs(prediction - target).sum() / denom) if denom > 1e-30 else 0.0


def _hf_ratio(field: np.ndarray) -> float:
    x = np.asarray(field, dtype=np.float64)
    x = x - x.mean()
    spectrum = np.abs(np.fft.rfft2(x)) ** 2
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.rfftfreq(x.shape[1])[None, :]
    radius = np.sqrt(fy * fy + fx * fx)
    total = float(spectrum.sum())
    return float(spectrum[radius >= 0.125].sum() / total) if total > 1e-18 else 0.0


def _iou(prediction: np.ndarray, target: np.ndarray, threshold: float) -> float:
    pred_mask = prediction >= threshold
    target_mask = target >= threshold
    union = np.logical_or(pred_mask, target_mask).sum()
    return float(np.logical_and(pred_mask, target_mask).sum() / union) if union > 0 else 1.0


def _gradient_mae(prediction: np.ndarray, target: np.ndarray) -> float:
    dy = np.abs(np.diff(prediction, axis=0) - np.diff(target, axis=0)).mean()
    dx = np.abs(np.diff(prediction, axis=1) - np.diff(target, axis=1)).mean()
    return float(0.5 * (dy + dx))


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"frames": 0, "metrics": {}}
    metrics: dict[str, Any] = {}
    for key, value in records[0].items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        values = [float(r[key]) for r in records if r.get(key) is not None]
        if not values:
            metrics[key] = {"mean": None, "std": None, "min": None, "max": None}
            continue
        arr = np.asarray(values, dtype=np.float64)
        metrics[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return {"frames": len(records), "metrics": metrics}


def _save_preview(
    gt_phys: np.ndarray,
    pred_phys: np.ndarray,
    meta: list[dict[str, Any]],
    fields: Sequence[str],
    out_path: Path,
    count: int,
) -> None:
    n_show = min(count, len(meta))
    if n_show <= 0:
        return
    fig, axes = plt.subplots(
        n_show,
        len(fields) * 3,
        figsize=(4.0 * len(fields) * 3, 2.6 * n_show),
        dpi=150,
    )
    axes = np.atleast_2d(axes)
    for row in range(n_show):
        for channel, field in enumerate(fields):
            gt = gt_phys[row, channel]
            pred = pred_phys[row, channel]
            err = np.abs(pred - gt)
            vmin, vmax = float(gt.min()), float(gt.max())
            if vmax <= vmin:
                vmax = vmin + 1.0
            panels = (
                (gt, f"{field} GT", "inferno", vmin, vmax),
                (pred, f"{field} AE", "inferno", vmin, vmax),
                (err, f"{field} |error|", "magma", 0.0, float(err.max()) if err.size else 1.0),
            )
            for offset, (image, title, cmap, lo, hi) in enumerate(panels):
                ax = axes[row, channel * 3 + offset]
                ax.imshow(
                    image, cmap=cmap, vmin=lo, vmax=hi,
                    origin="lower", aspect="auto",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(title, fontsize=9)
                if offset == 1:
                    ax.text(
                        0.03, 0.06,
                        f"RMSE {np.sqrt(np.mean((pred - gt) ** 2)):.3g} | "
                        f"NMAE {_nmae_pct(pred, gt):.2f}%",
                        transform=ax.transAxes,
                        color="white",
                        fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65),
                    )
        case = meta[row].get("case", "")
        frame = meta[row].get("frame", "")
        axes[row, 0].set_ylabel(f"{case}\nf{frame}", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Stage-1 FlameDiff autoencoder.")
    parser.add_argument("--ckpt", default="weights/EnDecoder_new.ckpt", help="Autoencoder, FlameAgent, or old stage-2 checkpoint.")
    parser.add_argument("--config", default="config/default_training.yaml", help="Config for data path and split defaults.")
    parser.add_argument("--data-root", default=None, help="Override dataset path.")
    parser.add_argument("--fields", default=None, help="Comma-separated fields; defaults to checkpoint or config.")
    parser.add_argument("--split", choices=("train", "val", "test", "holdout"), default="test")
    parser.add_argument("--frame-range", type=_parse_pair, default=None, help="Override split frame range, e.g. 170,200.")
    parser.add_argument("--holdout-cases", default=None, help="Comma-separated holdout cases.")
    parser.add_argument("--panel", choices=("all", "test9"), default="all", help="Evaluate all frames or the canonical 9-case panel.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of frames.")
    parser.add_argument("--range-mode", choices=("auto", "checkpoint", "train", "global"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--preview-count", type=int, default=4)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--no-npz", action="store_true")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    cfg = load_config(args.config) if Path(args.config).is_file() else {}
    data_cfg = cfg.get("data", {})
    device = resolve_device(args.device)
    loaded = _load_autoencoder(args.ckpt, device)
    model = loaded["model"]
    ae_config = loaded["ae_config"]
    ckpt_fields = loaded["fields"]
    checkpoint_is_new = loaded["kind"] in {"autoencoder_agent", "flame_agent"}

    fields = _parse_fields(args.fields) or ckpt_fields or tuple(data_cfg.get("fields", ["T"]))
    if len(fields) != int(ae_config["in_channels"]):
        if ckpt_fields:
            fields = ckpt_fields
        if len(fields) != int(ae_config["in_channels"]):
            parser.error(
                f"fields={fields} has {len(fields)} channels but checkpoint expects "
                f"{ae_config['in_channels']}; pass --fields explicitly"
            )

    data_root = args.data_root or cfg.get("cache_path")
    if not data_root:
        parser.error("--data-root is required when the config has no cache_path")

    holdout_cases = (
        tuple(p.strip() for p in args.holdout_cases.split(",") if p.strip())
        if args.holdout_cases is not None
        else tuple(data_cfg.get("holdout_cases", []))
    )
    split_cfg = loaded["split_config"]
    if args.frame_range is not None:
        frame_range = args.frame_range
    elif f"{args.split}_frames" in split_cfg:
        frame_range = tuple(int(v) for v in split_cfg[f"{args.split}_frames"])
    else:
        defaults = {
            "train": tuple(data_cfg.get("train_frames", [0, 130])),
            "val": tuple(data_cfg.get("val_frames", [140, 160])),
            "test": tuple(data_cfg.get("test_frames", [170, 200])),
            "holdout": tuple(data_cfg.get("test_frames", [170, 200])),
        }
        frame_range = defaults[args.split]

    ranges, range_source = _normalization(
        args.range_mode,
        loaded["field_ranges"],
        data_root=data_root,
        fields=fields,
        train_frames=tuple(data_cfg.get("train_frames", [0, 130])),
        holdout_cases=holdout_cases,
        checkpoint_is_new=checkpoint_is_new,
    )
    missing = [fn for fn in fields if fn not in ranges]
    if missing:
        parser.error(f"No normalization range for fields {missing}")

    ds = FlameDiffDataset(
        data_root,
        fields=fields,
        split=args.split,
        frame_range=frame_range,
        field_ranges=ranges,
        holdout_cases=holdout_cases,
        normalize=True,
    )
    indices = ds.test9_indices() if args.panel == "test9" else list(range(len(ds)))
    if args.limit is not None:
        indices = indices[: args.limit]
    if not indices:
        parser.error("No frames selected")
    meta = [ds.sample_meta(i) for i in indices]
    loader = DataLoader(
        Subset(ds, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    out_dir = Path(args.out_dir) if args.out_dir else (
        Path("outputs") / f"eval_autoencoder_{Path(args.ckpt).stem}_{args.split}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    gt_all: list[np.ndarray] = []
    pred_all: list[np.ndarray] = []
    latent_channels = int(
        getattr(model, "latent_channels", ae_config.get("latent_channels", 1))
    )
    latent_sum = torch.zeros(latent_channels, dtype=torch.float64)
    latent_sq = torch.zeros_like(latent_sum)
    latent_min = torch.full_like(latent_sum, float("inf"))
    latent_max = torch.full_like(latent_sum, float("-inf"))
    latent_sat = torch.zeros_like(latent_sum)
    latent_count = 0
    offset = 0
    t0 = perf_counter()

    print(
        f"[AE] ckpt={args.ckpt} kind={loaded['kind']} fields={fields} "
        f"arch={ae_config.get('arch')} frames={len(indices)} range={range_source}",
        flush=True,
    )

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            latent = model.encoder(batch)
            prediction = model.decoder(latent)

            z = latent.to(dtype=torch.float64)
            latent_sum += z.sum(dim=(0, 2, 3)).cpu()
            latent_sq += z.square().sum(dim=(0, 2, 3)).cpu()
            latent_min = torch.minimum(latent_min, z.amin(dim=(0, 2, 3)).cpu())
            latent_max = torch.maximum(latent_max, z.amax(dim=(0, 2, 3)).cpu())
            latent_sat += (z.abs() >= 0.99).sum(dim=(0, 2, 3)).cpu()
            latent_count += int(z.shape[0] * z.shape[2] * z.shape[3])

            batch_cpu = batch.detach().float().cpu()
            pred_cpu = prediction.detach().float().cpu()
            gt_all.append(batch_cpu.numpy())
            pred_all.append(pred_cpu.numpy())

            for i in range(batch_cpu.shape[0]):
                info = meta[offset + i]
                for channel, field in enumerate(fields):
                    p_norm = pred_cpu[i, channel]
                    g_norm = batch_cpu[i, channel]
                    diff_norm = p_norm - g_norm
                    mse_norm = float(diff_norm.square().mean().item())
                    lo, hi = ranges[field]
                    span = hi - lo
                    p_phys = p_norm.numpy().astype(np.float64) * span + lo
                    g_phys = g_norm.numpy().astype(np.float64) * span + lo
                    diff_phys = p_phys - g_phys
                    item: dict[str, Any] = {
                        "case": info["case"],
                        "slice": info["slice"],
                        "frame": int(info["frame"]),
                        "rmse_norm": math.sqrt(mse_norm),
                        "mae_norm": float(diff_norm.abs().mean().item()),
                        "psnr_db": _psnr(mse_norm),
                        "ssim": _ssim(p_norm.unsqueeze(0).unsqueeze(0), g_norm.unsqueeze(0).unsqueeze(0)),
                        "rmse_phys": float(np.sqrt(np.mean(diff_phys ** 2))),
                        "mae_phys": float(np.mean(np.abs(diff_phys))),
                        "max_abs_phys": float(np.max(np.abs(diff_phys))),
                        "nmae_pct": _nmae_pct(p_phys, g_phys),
                        "gradient_mae_phys": _gradient_mae(p_phys, g_phys),
                        "hf_pct": 100.0 * _hf_ratio(p_phys),
                        "gt_hf_pct": 100.0 * _hf_ratio(g_phys),
                    }
                    if field == "T":
                        item["iou_1200k"] = _iou(p_phys, g_phys, 1200.0)
                    records.append({"field": field, **item})
            offset += batch_cpu.shape[0]
            print(f"[AE] processed {offset}/{len(indices)}", flush=True)

    elapsed = perf_counter() - t0
    per_field: dict[str, Any] = {}
    per_case: dict[str, Any] = {}
    for field in fields:
        field_records = [r for r in records if r["field"] == field]
        per_field[field] = _summarize(field_records)
        per_case[field] = {
            case: _summarize([r for r in field_records if r["case"] == case])
            for case in sorted({r["case"] for r in field_records})
        }

    mean = (latent_sum / max(latent_count, 1)).tolist()
    second = (latent_sq / max(latent_count, 1)).tolist()
    std = [math.sqrt(max(v - m * m, 0.0)) for v, m in zip(second, mean)]
    latent_stats = {
        "mean": mean,
        "std": std,
        "min": latent_min.tolist(),
        "max": latent_max.tolist(),
        "saturation_abs_ge_0.99_pct": (
            (100.0 * latent_sat / max(latent_count, 1)).tolist()
        ),
    }

    gt_np = np.concatenate(gt_all, axis=0)
    pred_np = np.concatenate(pred_all, axis=0)
    gt_phys = np.stack(
        [gt_np[:, c] * (ranges[fn][1] - ranges[fn][0]) + ranges[fn][0] for c, fn in enumerate(fields)],
        axis=1,
    )
    pred_phys = np.stack(
        [pred_np[:, c] * (ranges[fn][1] - ranges[fn][0]) + ranges[fn][0] for c, fn in enumerate(fields)],
        axis=1,
    )

    report = {
        "checkpoint": str(args.ckpt),
        "checkpoint_kind": loaded["kind"],
        "ae_config": ae_config,
        "fields": list(fields),
        "units": {fn: FIELD_UNITS.get(fn, "a.u.") for fn in fields},
        "split": args.split,
        "panel": args.panel,
        "frame_range": list(frame_range),
        "holdout_cases": list(holdout_cases),
        "frames": len(indices),
        "normalization": {
            "source": range_source,
            "field_ranges": {k: list(v) for k, v in ranges.items()},
        },
        "latent": latent_stats,
        "per_field": per_field,
        "per_case": per_case,
        "elapsed_seconds": elapsed,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    if not args.no_npz:
        np.savez_compressed(
            out_dir / "fields.npz",
            gt_norm=gt_np,
            pred_norm=pred_np,
            gt_phys=gt_phys,
            pred_phys=pred_phys,
            fields=np.asarray(fields),
            cases=np.asarray([m["case"] for m in meta]),
            slices=np.asarray([m["slice"] for m in meta]),
            frames=np.asarray([m["frame"] for m in meta], dtype=np.int64),
        )

    if not args.no_preview:
        _save_preview(
            gt_phys, pred_phys, meta, fields,
            out_dir / "preview.png", args.preview_count,
        )

    for field in fields:
        summary = per_field[field]["metrics"]
        unit = FIELD_UNITS.get(field, "a.u.")
        r = summary["rmse_phys"]["mean"]
        m = summary["mae_phys"]["mean"]
        nm = summary["nmae_pct"]["mean"]
        ps = summary["psnr_db"]["mean"]
        ss = summary["ssim"]["mean"]
        grad = summary["gradient_mae_phys"]["mean"]
        hf = summary["hf_pct"]["mean"]
        gt_hf = summary["gt_hf_pct"]["mean"]
        extra = ""
        if "iou_1200k" in summary:
            extra = f" | IoU1200K={summary['iou_1200k']['mean']:.3f}"
        ps_text = "n/a" if ps is None else f"{ps:.2f}"
        print(
            f"[{field}] RMSE={r:.4g} {unit} | MAE={m:.4g} {unit} | NMAE={nm:.2f}% | "
            f"PSNR={ps_text} dB | SSIM={ss:.4f} | GradMAE={grad:.4g} {unit} | "
            f"HF={hf:.2f}% (GT {gt_hf:.2f}%){extra}",
            flush=True,
        )
    print(
        f"[latent] std={np.round(latent_stats['std'], 4).tolist()} "
        f"sat(|z|>=0.99)={np.round(latent_stats['saturation_abs_ge_0.99_pct'], 2).tolist()}%",
        flush=True,
    )
    print(f"[AE] saved to {out_dir} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
