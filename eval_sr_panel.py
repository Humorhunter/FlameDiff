#!/usr/bin/env python3
"""Batched multi-scale (2x-16x) SR evaluation on expanded test panels (test45 / test135 / test1350).

Supports evaluating Bicubic, dedicated per-scale supervised SpatialUNet, and unconditional
FlameDiff + Adap-DPS on a lightweight pre-packed .npz file (e.g. test135_T.npz, ~18 MB)
or directly from the dataset directory, reporting mean +/- std across all evaluated frames.

Example (RTX 4060 8 GB, test135, all 4 scales):
    python -u eval_sr_panel.py \
      --npz test135_T.npz \
      --prior-ckpt best.pt \
      --unet-dir ./unet_ckpts \
      --out-dir ./eval_test135 \
      --scales 2,4,8,16 \
      --batch-size 15 \
      --steps 100 \
      --draws 4 \
      --resume
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from spatial_baselines import SpatialUNet
from spatial_eval import _ssim
from spatial_mmps_observation import SpatialObservation
from training.FlameAgent import FlameAgent
from training.config_utils import resolve_device


def _nmae_pct(pred: np.ndarray, tgt: np.ndarray) -> float:
    denom = float(np.abs(tgt).sum())
    return float(100.0 * np.abs(pred - tgt).sum() / denom) if denom > 1e-30 else 0.0


def _hf_pct(field_2d: np.ndarray) -> float:
    x = np.asarray(field_2d, dtype=np.float64)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft2(x)) ** 2
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.rfftfreq(x.shape[1])[None, :]
    kr = np.sqrt(fy * fy + fx * fx)
    total = float(spec.sum())
    return float(100.0 * spec[kr >= 0.125].sum() / total) if total > 1e-18 else 0.0


def _iou(pred: np.ndarray, tgt: np.ndarray, thresh: float = 1200.0) -> float:
    pm = pred >= thresh
    tm = tgt >= thresh
    u = np.logical_or(pm, tm).sum()
    return float(np.logical_and(pm, tm).sum() / u) if u > 0 else 1.0


def _summarize_metrics(
    pred_mean_k: np.ndarray,
    pred_d1_k: np.ndarray,
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    seconds_per_draw_frame: float,
) -> Dict[str, Any]:
    lo, hi = float(train_range[0]), float(train_range[1])
    span = hi - lo
    region = torch.ones((1, 1, gt_k.shape[1], gt_k.shape[2]), dtype=torch.bool)

    rmses, maes, nmaes, ssims, ious, hf_d1s, hf_gts = [], [], [], [], [], [], []
    by_case: Dict[str, List[float]] = {}

    for i in range(len(gt_k)):
        p = pred_mean_k[i]
        p1 = pred_d1_k[i]
        g = gt_k[i]
        diff = p - g
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mae = float(np.mean(np.abs(diff)))
        nmae = _nmae_pct(p, g)
        p_n = torch.from_numpy(((p - lo) / span).astype(np.float32))[None, None]
        g_n = torch.from_numpy(((g - lo) / span).astype(np.float32))[None, None]
        ssim = float(_ssim(p_n, g_n, region))
        iou = _iou(p, g, 1200.0)
        hf1 = _hf_pct(p1)
        hfg = _hf_pct(g)

        rmses.append(rmse)
        maes.append(mae)
        nmaes.append(nmae)
        ssims.append(ssim)
        ious.append(iou)
        hf_d1s.append(hf1)
        hf_gts.append(hfg)
        by_case.setdefault(cases[i], []).append(rmse)

    def _ms(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}

    return {
        "n_samples": len(gt_k),
        "seconds_per_draw_frame": float(seconds_per_draw_frame),
        "rmse_k": _ms(rmses),
        "mae_k": _ms(maes),
        "nmae_pct": _ms(nmaes),
        "ssim": _ms(ssims),
        "iou_1200k": _ms(ious),
        "hf_pct_d1": _ms(hf_d1s),
        "hf_pct_gt": _ms(hf_gts),
        "per_case_rmse_mean": {c: float(np.mean(v)) for c, v in sorted(by_case.items())},
    }


def _load_panel(
    npz_path: Optional[str],
    data_root: Optional[str],
    panel: str,
    max_samples: Optional[int],
) -> Tuple[np.ndarray, List[str], List[str], List[int], Tuple[float, float]]:
    if npz_path:
        d = np.load(npz_path, allow_pickle=False)
        gt_k = np.asarray(d["gt_k"], dtype=np.float32)
        cases = [str(x) for x in d["cases"].tolist()]
        slices = [str(x) for x in d["slices"].tolist()]
        frames = [int(x) for x in d["frames"].tolist()]
        tr = d["train_range"].tolist()
        train_range = (float(tr[0]), float(tr[1]))
    else:
        if not data_root:
            raise ValueError("Provide either --npz or --data-root")
        from dataset import FlameDiffDataset, compute_train_stats

        ds = FlameDiffDataset(data_root, fields=("T",), split="test", frame_range=(170, 200), normalize=False)
        _, stats = compute_train_stats(data_root, fields=("T",), train_frames=(0, 130))
        train_range = (float(stats["T"]["min"]), float(stats["T"]["max"]))

        if panel == "test9":
            indices = ds.test9_indices()
        elif panel == "test45":
            indices = [i for i in range(len(ds)) if ds.sample_meta(i)["frame"] == 185]
        elif panel == "test135":
            indices = [i for i in range(len(ds)) if ds.sample_meta(i)["frame"] in (175, 185, 195)]
        elif panel == "full":
            indices = list(range(len(ds)))
        else:
            raise ValueError(f"Unknown panel: {panel}")

        gt_list, cases, slices, frames = [], [], [], []
        for idx in indices:
            meta = ds.sample_meta(idx)
            gt_list.append(ds[idx].squeeze(0).numpy())
            cases.append(meta["case"])
            slices.append(meta["slice"])
            frames.append(int(meta["frame"]))
        gt_k = np.stack(gt_list, axis=0).astype(np.float32)

    if max_samples is not None and max_samples > 0:
        gt_k = gt_k[:max_samples]
        cases = cases[:max_samples]
        slices = slices[:max_samples]
        frames = frames[:max_samples]
    return gt_k, cases, slices, frames, train_range


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def _eval_bicubic(
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    scale: int,
    device: torch.device,
) -> Dict[str, Any]:
    lo, hi = train_range
    span = hi - lo
    op = SpatialObservation("sr", sr_scale=scale)
    gt_n = torch.from_numpy(((gt_k - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
    obs = op.measure(gt_n)
    _sync(device)
    t0 = perf_counter()
    pred_n = F.interpolate(obs, size=(gt_k.shape[1], gt_k.shape[2]), mode="bicubic", align_corners=False)
    _sync(device)
    spf = (perf_counter() - t0) / len(gt_k)
    pred_k = pred_n.squeeze(1).cpu().numpy() * span + lo
    return _summarize_metrics(pred_k, pred_k, gt_k, cases, train_range, spf)


@torch.no_grad()
def _eval_unet(
    unet_ckpt: Path,
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    scale: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    lo, hi = train_range
    span = hi - lo
    ck = torch.load(unet_ckpt, map_location="cpu", weights_only=False)
    model = SpatialUNet("sr", base_channels=int(ck.get("base_channels", 32))).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    op = SpatialObservation("sr", sr_scale=scale)
    preds_proj = []
    _sync(device)
    t0 = perf_counter()
    for start in range(0, len(gt_k), batch_size):
        chunk = gt_k[start : start + batch_size]
        gt_n = torch.from_numpy(((chunk - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
        obs = op.measure(gt_n)
        raw_n = model(obs, op)
        proj_n = op.project(raw_n, obs)
        preds_proj.append((proj_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))
    _sync(device)
    spf = (perf_counter() - t0) / len(gt_k)
    pred_k = np.concatenate(preds_proj, axis=0)
    return _summarize_metrics(pred_k, pred_k, gt_k, cases, train_range, spf)


def _eval_adap_dps(
    agent: FlameAgent,
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    scale: int,
    *,
    batch_size: int,
    steps: int,
    draws: int,
    dps_weight: float,
    gmax: int,
    seed: int,
    use_bf16: bool,
    device: torch.device,
) -> Dict[str, Any]:
    lo, hi = agent.field_ranges["T"]
    span = hi - lo
    op = SpatialObservation("sr", sr_scale=scale)

    n = len(gt_k)
    n_batches = (n + batch_size - 1) // batch_size
    pred_sum = np.zeros_like(gt_k, dtype=np.float64)
    pred_d1 = np.zeros_like(gt_k, dtype=np.float32)

    _sync(device)
    t0 = perf_counter()
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    for b_idx, start in enumerate(range(0, n, batch_size), start=1):
        end = min(start + batch_size, n)
        chunk = gt_k[start:end]
        gt_n = torch.from_numpy(((chunk - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
        obs = op.measure(gt_n)

        for d in range(draws):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                raw_n, _ = agent.sample_adap_dps(
                    obs,
                    op.measure,
                    project_fn=None,
                    steps=steps,
                    dps_weight=dps_weight,
                    guidance_max_timestep=gmax,
                    channel_balance=True,
                    seed=seed + d * 1000 + b_idx,
                )
            proj_n = op.project(raw_n.float(), obs)
            proj_k = agent.denormalize(proj_n).squeeze(1).cpu().numpy()
            pred_sum[start:end] += proj_k
            if d == 0:
                pred_d1[start:end] = proj_k.astype(np.float32)

        elapsed = perf_counter() - t0
        done_df = end * draws
        eta = elapsed / done_df * (n * draws - done_df)
        print(
            f"  [Adap-DPS {scale:2d}x] batch {b_idx}/{n_batches} ({end}/{n} frames) | "
            f"{elapsed / done_df:.2f} s/draw-frame | elapsed {elapsed/60:.1f}m | ETA {eta/60:.1f}m",
            flush=True,
        )

    _sync(device)
    spf = (perf_counter() - t0) / (n * draws)
    pred_mean = (pred_sum / draws).astype(np.float32)
    return _summarize_metrics(pred_mean, pred_d1, gt_k, cases, train_range, spf)


def _format_summary_md(results: Dict[str, Any]) -> str:
    n = results["n_samples"]
    scales = results["scales"]
    lines = [
        f"# 2×–16× 超分辨率大样本评测结果（N = {n} 帧，mean ± std）",
        "",
        "| 倍率 | 方法 | RMSE [K] | MAE [K] | NMAE [%] | SSIM | 1200K IoU | HF% (d1) | 耗时 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    label_map = {
        "bicubic": "`Bicubic`",
        "unet_proj": "监督 `U-Net`（专用）",
        "unet_4x_cross": "监督 `U-Net`（复用 4×）",
        "adap_dps": "**新版 `best_ep136 + Adap-DPS`**",
    }
    for sc_key, methods in scales.items():
        first = True
        for mkey in ("bicubic", "unet_proj", "unet_4x_cross", "adap_dps"):
            if mkey not in methods:
                continue
            m = methods[mkey]
            sc_col = f"**{sc_key}**" if first else ""
            first = False
            spf = m["seconds_per_draw_frame"]
            t_str = f"{spf*1000:.2f} ms" if spf < 0.05 else f"{spf:.2f} s/draw"
            lines.append(
                f"| {sc_col} | {label_map[mkey]} "
                f"| {m['rmse_k']['mean']:.2f} ± {m['rmse_k']['std']:.2f} "
                f"| {m['mae_k']['mean']:.2f} ± {m['mae_k']['std']:.2f} "
                f"| {m['nmae_pct']['mean']:.2f}% ± {m['nmae_pct']['std']:.2f}% "
                f"| {m['ssim']['mean']:.4f} ± {m['ssim']['std']:.4f} "
                f"| {m['iou_1200k']['mean']:.3f} ± {m['iou_1200k']['std']:.3f} "
                f"| {m['hf_pct_d1']['mean']:.2f}% ± {m['hf_pct_d1']['std']:.2f}% "
                f"| {t_str} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Batched 2x-16x SR evaluation reporting mean +/- std.")
    p.add_argument("--npz", default=None, help="Pre-packed test panel .npz (e.g. test135_T.npz).")
    p.add_argument("--data-root", default=None, help="Dataset directory (used if --npz is omitted).")
    p.add_argument("--panel", choices=("test9", "test45", "test135", "full"), default="test135")
    p.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing.")
    p.add_argument("--scales", default="2,4,8,16")
    p.add_argument("--unet-dir", default=None, help="Directory containing unet_sr_{2,4,8,16}x.pt.")
    p.add_argument("--prior-ckpt", default=None, help="Path to Stage-2 unconditional FlameDiff checkpoint.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch-size", type=int, default=15)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--dps-weight", type=float, default=0.30)
    p.add_argument("--guidance-max-timestep", type=int, default=950)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast during Adap-DPS (RTX 40xx / A100).")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true", help="Skip scales/methods already present in out-dir/results.json.")
    args = p.parse_args()

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    md_path = out_dir / "summary.md"

    gt_k, cases, slices, frames, train_range = _load_panel(args.npz, args.data_root, args.panel, args.max_samples)
    scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]
    print(f"Device={device} | N={len(gt_k)} frames | scales={scales} | batch={args.batch_size} | bf16={args.bf16}", flush=True)

    if args.resume and res_path.is_file():
        results = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        results = {
            "device": str(device),
            "n_samples": len(gt_k),
            "train_range": list(train_range),
            "steps": args.steps,
            "draws": args.draws,
            "dps_weight": args.dps_weight,
            "bf16": bool(args.bf16 and device.type == "cuda"),
            "scales": {},
        }

    agent = None
    if args.prior_ckpt:
        agent, _ = FlameAgent.from_checkpoint(args.prior_ckpt, device=device)
        print(f"Loaded FlameAgent from {args.prior_ckpt} (fields={agent.fields})", flush=True)

    def _save() -> None:
        res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        md_path.write_text(_format_summary_md(results), encoding="utf-8")

    for sc in scales:
        sc_key = f"{sc}x"
        sc_dict = results["scales"].setdefault(sc_key, {})

        if "bicubic" not in sc_dict:
            m = _eval_bicubic(gt_k, cases, train_range, sc, device)
            sc_dict["bicubic"] = m
            print(f"[{sc_key} Bicubic] RMSE={m['rmse_k']['mean']:.2f}±{m['rmse_k']['std']:.2f} K | NMAE={m['nmae_pct']['mean']:.2f}% | SSIM={m['ssim']['mean']:.4f} | HF={m['hf_pct_d1']['mean']:.2f}%", flush=True)
            _save()

        if args.unet_dir:
            u_ckpt = Path(args.unet_dir) / f"unet_sr_{sc}x.pt"
            if u_ckpt.is_file() and "unet_proj" not in sc_dict:
                m = _eval_unet(u_ckpt, gt_k, cases, train_range, sc, max(args.batch_size, 15), device)
                sc_dict["unet_proj"] = m
                print(f"[{sc_key} U-Net]   RMSE={m['rmse_k']['mean']:.2f}±{m['rmse_k']['std']:.2f} K | NMAE={m['nmae_pct']['mean']:.2f}% | SSIM={m['ssim']['mean']:.4f} | HF={m['hf_pct_d1']['mean']:.2f}%", flush=True)
                _save()
            u4_ckpt = Path(args.unet_dir) / "unet_sr_4x.pt"
            if sc != 4 and u4_ckpt.is_file() and "unet_4x_cross" not in sc_dict:
                m = _eval_unet(u4_ckpt, gt_k, cases, train_range, sc, max(args.batch_size, 15), device)
                sc_dict["unet_4x_cross"] = m
                print(f"[{sc_key} U-Net4x] RMSE={m['rmse_k']['mean']:.2f}±{m['rmse_k']['std']:.2f} K | NMAE={m['nmae_pct']['mean']:.2f}%", flush=True)
                _save()

        if agent is not None and "adap_dps" not in sc_dict:
            m = _eval_adap_dps(
                agent,
                gt_k,
                cases,
                train_range,
                sc,
                batch_size=args.batch_size,
                steps=args.steps,
                draws=args.draws,
                dps_weight=args.dps_weight,
                gmax=args.guidance_max_timestep,
                seed=args.seed,
                use_bf16=args.bf16,
                device=device,
            )
            sc_dict["adap_dps"] = m
            print(
                f"[{sc_key} Adap-DPS] RMSE={m['rmse_k']['mean']:.2f}±{m['rmse_k']['std']:.2f} K | "
                f"NMAE={m['nmae_pct']['mean']:.2f}% | SSIM={m['ssim']['mean']:.4f} | "
                f"IoU={m['iou_1200k']['mean']:.3f} | HF={m['hf_pct_d1']['mean']:.2f}% (GT {m['hf_pct_gt']['mean']:.2f}%)",
                flush=True,
            )
            _save()

    print(f"Done. Results saved to {res_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
