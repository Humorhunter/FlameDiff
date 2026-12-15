#!/usr/bin/env python3
"""Canonical Adap-DPS Inference & Evaluation for Unconditional FlameDiff.

Supports matched-channel tasks without retraining:
  - uncond:  unconditional prior samples
  - sr:      2x / 4x / 8x / 16x block-average super-resolution
  - sensors: 8-point sparse sensor reconstruction
  - inpaint: central rectangular region inpainting

Reports RMSE, MAE, NMAE (%), SSIM, 1200K IoU (for T), and 2D FFT HF% energy ratio.

Usage:
    python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt --task sr --sr-scale 4 --draws 4
    python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt --task sensors --draws 4
    python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt --task uncond --num 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import FlameDiffDataset
from physics_eval import compute_gradient_metrics, compute_radial_spectra
from spatial_mmps_observation import SpatialObservation
from training.FlameAgent import FlameAgent
from training.config_utils import load_config, resolve_device


def _nmae_pct(pred: np.ndarray, tgt: np.ndarray) -> float:
    denom = float(np.abs(tgt).sum())
    return float(100.0 * np.abs(pred - tgt).sum() / denom) if denom > 1e-30 else 0.0


def _hf_ratio(field_2d: np.ndarray) -> float:
    x = np.asarray(field_2d, dtype=np.float64)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft2(x)) ** 2
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.rfftfreq(x.shape[1])[None, :]
    kr = np.sqrt(fy * fy + fx * fx)
    total = float(spec.sum())
    return float(spec[kr >= 0.125].sum() / total) if total > 1e-18 else 0.0


def _iou(pred: np.ndarray, tgt: np.ndarray, thresh: float) -> float:
    pm = pred >= thresh
    tm = tgt >= thresh
    u = np.logical_or(pm, tm).sum()
    return float(np.logical_and(pm, tm).sum() / u) if u > 0 else 1.0


def _save_preview(gt_phys: np.ndarray, pred_phys: np.ndarray, fields: tuple[str, ...], cases: list[str], out_png: Path) -> None:
    n_show = min(4, len(cases))
    n_ch = len(fields)
    fig, axes = plt.subplots(n_show, n_ch * 2, figsize=(4.0 * n_ch * 2, 2.5 * n_show), dpi=150)
    if n_show == 1:
        axes = axes[None, :]
    for r in range(n_show):
        for c, fn in enumerate(fields):
            g = gt_phys[r, c]
            p = pred_phys[r, c]
            vmin, vmax = float(g.min()), float(g.max())
            ax_g = axes[r, 2 * c]
            ax_p = axes[r, 2 * c + 1]
            ax_g.imshow(g, cmap="inferno", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
            ax_p.imshow(p, cmap="inferno", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
            ax_g.set_xticks([]); ax_g.set_yticks([])
            ax_p.set_xticks([]); ax_p.set_yticks([])
            if r == 0:
                ax_g.set_title(f"{fn} GT", fontsize=10)
                ax_p.set_title(f"{fn} Adap-DPS", fontsize=10)
            if c == 0:
                ax_g.set_ylabel(cases[r], fontsize=10)
            rmse = float(np.sqrt(np.mean((p - g) ** 2)))
            nm = _nmae_pct(p, g)
            ax_p.text(
                0.03, 0.06, f"RMSE {rmse:.3g} | NMAE {nm:.2f}%",
                transform=ax_p.transAxes, color="white", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65),
            )
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adap-DPS inference for canonical unconditional FlameDiff.")
    parser.add_argument("--ckpt", required=True, help="Path to Stage-2 prior checkpoint (best.pt).")
    parser.add_argument("--config", default="config/default_training.yaml", help="Path to YAML config (for data path & defaults).")
    parser.add_argument("--data-root", default=None, help="Optional override for dataset path.")
    parser.add_argument("--task", choices=("uncond", "sr", "sensors", "inpaint"), default="sr")
    parser.add_argument("--sr-scale", type=int, default=4, help="Super-resolution scale factor (2, 4, 8, 16).")
    parser.add_argument("--split", choices=("val", "test", "holdout"), default="test")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--dps-weight", type=float, default=None)
    parser.add_argument("--guidance-max-timestep", type=int, default=None)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--obs-noise", type=float, default=0.0, help="Relative Gaussian obs noise (fraction of norm_std).")
    parser.add_argument("--no-project", action="store_true", help="Disable exact linear measurement projection.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num", type=int, default=4, help="Sample count for --task uncond.")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config) if Path(args.config).is_file() else {}
    dps_cfg = cfg.get("adap_dps", {})
    device = resolve_device(args.device)

    agent, ckpt = FlameAgent.from_checkpoint(args.ckpt, device=device)
    fields = agent.fields
    steps = int(args.steps if args.steps is not None else dps_cfg.get("steps", 100))
    dps_weight = float(args.dps_weight if args.dps_weight is not None else dps_cfg.get("dps_weight", 0.30))
    gmax = int(args.guidance_max_timestep if args.guidance_max_timestep is not None else dps_cfg.get("guidance_max_timestep", 950))
    draws = int(args.draws if args.draws is not None else dps_cfg.get("draws", 4))

    suffix = f"_{args.sr_scale}x" if args.task == "sr" else ""
    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.ckpt).parent / f"eval_{args.task}{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "uncond":
        t0 = perf_counter()
        samples_norm = agent.sample_unconditional(batch_size=args.num, steps=steps, seed=args.seed)
        samples_phys = agent.denormalize(samples_norm).cpu().numpy()
        print(f"[Uncond] Generated {args.num} samples in {perf_counter() - t0:.2f}s | shape={samples_phys.shape}", flush=True)
        np.savez_compressed(out_dir / "uncond_samples.npz", samples=samples_phys)
        fig, axes = plt.subplots(args.num, len(fields), figsize=(4.5 * len(fields), 2.5 * args.num), dpi=150)
        axes = np.atleast_2d(axes)
        if len(fields) == 1:
            axes = axes.reshape(args.num, 1)
        for r in range(args.num):
            for c, fn in enumerate(fields):
                axes[r, c].imshow(samples_phys[r, c], cmap="inferno", origin="lower", aspect="auto")
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(fn)
        plt.tight_layout()
        fig.savefig(out_dir / "uncond_preview.png", bbox_inches="tight")
        plt.close(fig)
        return

    data_root = args.data_root or cfg.get("cache_path")
    split_cfg = ckpt.get("split_config", {})
    frame_range = tuple(split_cfg.get(f"{args.split}_frames", [170, 200] if args.split != "val" else [140, 160]))
    holdout_cases = tuple(split_cfg.get("holdout_cases", []))
    ds = FlameDiffDataset(
        data_root,
        fields=fields,
        split=args.split,
        frame_range=frame_range,
        field_ranges=agent.field_ranges,
        holdout_cases=holdout_cases,
        normalize=True,
    )
    indices = ds.test9_indices()
    gt_norm = torch.stack([ds[i] for i in indices], dim=0).to(device)
    gt_phys = agent.denormalize(gt_norm).cpu().numpy()
    cases = [ds.sample_meta(i)["case"] for i in indices]

    sensors_xy = dps_cfg.get("sensors")
    op = SpatialObservation(
        args.task,
        num_channels=len(fields),
        observed_channels=tuple(range(len(fields))),
        sr_scale=args.sr_scale if args.task == "sr" else 4,
        sensor_coords_xy=sensors_xy,
    )
    obs = op.measure(gt_norm)
    if args.obs_noise > 0.0:
        g_noise = torch.Generator(device="cpu").manual_seed(args.seed + 9999)
        noise = torch.randn(obs.shape, generator=g_noise, dtype=obs.dtype).to(device)
        if len(fields) == 1:
            std_n = float(agent.channel_stats[fields[0]]["norm_std"]) if agent.channel_stats else 0.15
            obs = obs + noise * (args.obs_noise * std_n)
        else:
            stds = torch.tensor(
                [float(agent.channel_stats[fn]["norm_std"]) for fn in fields], device=device, dtype=obs.dtype
            ).view((1, -1) + (1,) * (obs.ndim - 2))
            obs = obs + noise * (args.obs_noise * stds)

    proj_fn = None if args.no_project else op.project
    raw_draws = []
    proj_draws = []
    t0 = perf_counter()
    for d in range(draws):
        raw_n, proj_n = agent.sample_adap_dps(
            obs,
            op.measure,
            project_fn=proj_fn,
            steps=steps,
            dps_weight=dps_weight,
            guidance_max_timestep=gmax,
            channel_balance=bool(dps_cfg.get("channel_balance", True)),
            seed=args.seed + d,
        )
        raw_draws.append(agent.denormalize(raw_n).cpu().numpy())
        proj_draws.append(agent.denormalize(proj_n).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    spf = (perf_counter() - t0) / (len(indices) * draws)

    raw_arr = np.stack(raw_draws, axis=0)
    proj_arr = np.stack(proj_draws, axis=0)
    pred_mean = proj_arr.mean(axis=0)
    pred_d1 = proj_arr[0]

    # Evaluation mask: hole-only for inpaint, full field otherwise
    mask_np = op.mask(gt_norm).cpu().numpy()
    summary = {}
    for c, fn in enumerate(fields):
        rmses, maes, nmaes, hfs, gt_hfs, ious = [], [], [], [], [], []
        for i in range(len(cases)):
            p = pred_mean[i, c]
            g = gt_phys[i, c]
            region = (~mask_np[i, c]) if args.task == "inpaint" else np.ones_like(g, dtype=bool)
            diff = (p - g)[region]
            rmses.append(float(np.sqrt(np.mean(diff ** 2))))
            maes.append(float(np.mean(np.abs(diff))))
            nmaes.append(_nmae_pct(p[region], g[region]))
            hfs.append(_hf_ratio(pred_d1[i, c]))
            gt_hfs.append(_hf_ratio(g))
            if fn == "T":
                ious.append(_iou(p, g, 1200.0))
        grad_m = compute_gradient_metrics(pred_mean[:, c], gt_phys[:, c])
        spec_m = compute_radial_spectra(pred_mean[:, c], gt_phys[:, c])
        spec_d1 = compute_radial_spectra(pred_d1[:, c], gt_phys[:, c])
        pf_m = spec_m["per_frame"]
        pf_d1 = spec_d1["per_frame"]
        entry = {
            "rmse": float(np.mean(rmses)),
            "mae": float(np.mean(maes)),
            "nmae_pct": float(np.mean(nmaes)),
            "grad_mae": float(np.mean(grad_m["grad_mae"])),
            "grad_mag_rmse": float(np.mean(grad_m["grad_mag_rmse"])),
            "flame_front_rmse": float(np.mean(grad_m["flame_front_rmse"])),
            "hf_pct_d1": float(np.mean(hfs) * 100.0),
            "hf_pct_mean": float(np.mean(pf_m["hf_pct_pred"])),
            "hf_pct_gt": float(np.mean(gt_hfs) * 100.0),
            "hf_power_retention_d1": float(np.mean(pf_d1["hf_power_retention"])),
            "hf_power_retention_mean": float(np.mean(pf_m["hf_power_retention"])),
            "band_rmse_low": float(np.mean(pf_m["band_rmse_low"])),
            "band_rmse_mid": float(np.mean(pf_m["band_rmse_mid"])),
            "band_rmse_high": float(np.mean(pf_m["band_rmse_high"])),
        }
        if ious:
            entry["iou_1200k"] = float(np.mean(ious))
        summary[fn] = entry
        extra = f" | 1200K_IoU={entry['iou_1200k']:.3f}" if "iou_1200k" in entry else ""
        print(
            f"[Adap-DPS {args.task}{f'_{args.sr_scale}x' if args.task == 'sr' else ''} | {fn}] "
            f"RMSE={entry['rmse']:.3g} | MAE={entry['mae']:.3g} | GradMAE={entry['grad_mae']:.3g} | "
            f"NMAE={entry['nmae_pct']:.2f}%{extra} | "
            f"HF_Ret(d1/mean)={entry['hf_power_retention_d1']*100:.1f}%/{entry['hf_power_retention_mean']*100:.1f}% | "
            f"{spf:.2f} s/draw-frame",
            flush=True,
        )

    report = {
        "ckpt": str(args.ckpt),
        "task": args.task,
        "sr_scale": args.sr_scale if args.task == "sr" else None,
        "split": args.split,
        "cases": cases,
        "fields": list(fields),
        "steps": steps,
        "dps_weight": dps_weight,
        "guidance_max_timestep": gmax,
        "draws": draws,
        "obs_noise": args.obs_noise,
        "projected": not args.no_project,
        "seconds_per_draw_frame": spf,
        "summary": summary,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "fields.npz", gt=gt_phys, pred_mean=pred_mean, pred_d1=pred_d1, raw_d1=raw_arr[0])
    _save_preview(gt_phys, pred_mean, fields, cases, out_dir / "preview.png")
    print(f"Saved report & preview to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
