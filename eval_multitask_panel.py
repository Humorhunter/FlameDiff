#!/usr/bin/env python3
"""Unified multi-task benchmark evaluator across SR, sparse sensors, and inpainting.

Evaluates a single unconditional FlameDiff prior (via Adap-DPS) alongside classical
interpolants (Bicubic, Voronoi, IDW, Harmonic, Nearest) and optional deterministic
baselines (SpatialUNet, SpatialFNO) across a configurable suite of tasks on
test9 / test45 / test135 / full panels with resume support.

Supported task tokens (``--tasks``):
  - ``sr_{k}x``                    (e.g. sr_2x, sr_4x, sr_8x, sr_16x)
  - ``sensors_fixed8[_noise{p}]``  (canonical 8 sensors, optional Gaussian noise p%)
  - ``sensors_rand{K}[_noise{p}]`` (K random uniform sensors, optional noise p%)
  - ``inpaint_center``             (default central 96x128 hole)
  - ``inpaint_rand{S}``            (random SxS interior damaged box)
  - ``inpaint_stripe``             (vertical laser-shadow stripes)
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from model.FNO2d import SpatialFNO
from physics_eval import summarize_field_metrics
from spatial_baselines import SpatialUNet, idw_interpolate, inpaint_nearest_fill, interpolate, voronoi_interpolate
from spatial_mmps_observation import DEFAULT_SENSOR_COORDS_XY, SpatialObservation
from training.config_utils import resolve_device


DEFAULT_TASKS = (
    "sr_2x,sr_4x,sr_8x,sr_16x,"
    "sensors_fixed8,sensors_rand49,sensors_rand246,sensors_rand737,sensors_rand246_noise30,"
    "inpaint_center,inpaint_rand64,inpaint_stripe"
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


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


def parse_task_token(token: str) -> Dict[str, Any]:
    t = token.strip()
    m_sr = re.fullmatch(r"sr_(\d+)x", t)
    if m_sr:
        return {"token": t, "family": "sr", "scale": int(m_sr.group(1)), "noise": 0.0}

    m_sf = re.fullmatch(r"sensors_fixed8(?:_noise(\d+))?", t)
    if m_sf:
        noise = float(m_sf.group(1)) / 100.0 if m_sf.group(1) else 0.0
        return {"token": t, "family": "sensors", "num_sensors": 8, "fixed8": True, "noise": noise}

    m_srand = re.fullmatch(r"sensors_rand(\d+)(?:_noise(\d+))?", t)
    if m_srand:
        noise = float(m_srand.group(2)) / 100.0 if m_srand.group(2) else 0.0
        return {
            "token": t,
            "family": "sensors",
            "num_sensors": int(m_srand.group(1)),
            "fixed8": False,
            "noise": noise,
        }

    if t == "inpaint_center":
        return {"token": t, "family": "inpaint", "variant": "center", "noise": 0.0}

    m_irand = re.fullmatch(r"inpaint_rand(\d+)", t)
    if m_irand:
        return {"token": t, "family": "inpaint", "variant": "rand", "box_size": int(m_irand.group(1)), "noise": 0.0}

    if t == "inpaint_stripe":
        return {"token": t, "family": "inpaint", "variant": "stripe", "noise": 0.0}

    raise ValueError(f"Unsupported task token: {token}")


def _build_ops_for_task(spec: Dict[str, Any], n_samples: int, *, shared_mask: bool, seed: int) -> List[SpatialObservation]:
    fam = spec["family"]
    if fam == "sr":
        op = SpatialObservation("sr", sr_scale=spec["scale"])
        return [op] * n_samples
    if fam == "sensors":
        if spec["fixed8"]:
            op = SpatialObservation("sensors", sensor_coords_xy=DEFAULT_SENSOR_COORDS_XY)
            return [op] * n_samples
        if shared_mask:
            op = SpatialObservation.from_random_sensors(num_sensors=spec["num_sensors"], seed=seed)
            return [op] * n_samples
        return [
            SpatialObservation.from_random_sensors(num_sensors=spec["num_sensors"], seed=seed + i)
            for i in range(n_samples)
        ]
    # inpaint
    if spec["variant"] == "center":
        op = SpatialObservation("inpaint")
        return [op] * n_samples
    if spec["variant"] == "rand":
        s = spec["box_size"]
        if shared_mask:
            op = SpatialObservation.from_random_inpaint(box_hw=(s, s), seed=seed)
            return [op] * n_samples
        return [
            SpatialObservation.from_random_inpaint(box_hw=(s, s), seed=seed + i)
            for i in range(n_samples)
        ]
    # stripe
    if shared_mask:
        op = SpatialObservation.from_stripe_inpaint(seed=seed)
        return [op] * n_samples
    return [SpatialObservation.from_stripe_inpaint(seed=seed + i) for i in range(n_samples)]


def _inpaint_region_mask(ops: List[SpatialObservation], n_samples: int) -> Optional[np.ndarray]:
    if ops[0].task != "inpaint":
        return None
    masks = [~ops[i].mask()[0, 0].numpy() for i in range(n_samples)]
    return np.stack(masks, axis=0)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_identity(path: str | Path, ckpt: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Identify the actual checkpoint contents and record training metadata when present."""
    path = Path(path)
    if ckpt is None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch")
    val_loss = ckpt.get("val_loss")
    return {
        "filename": path.name,
        "sha256": _sha256_file(path),
        "epoch": int(epoch) if epoch is not None else None,
        "val_loss": float(val_loss) if val_loss is not None else None,
    }


def _validate_resume(results: Dict[str, Any], provenance: Dict[str, Any]) -> None:
    """Refuse to reuse results created with different or missing provenance."""
    if results.get("provenance") != provenance:
        raise ValueError("Resume provenance mismatch or missing provenance. Use a new output directory.")
    if not isinstance(results.get("tasks"), dict):
        raise ValueError("Resume results have no valid tasks mapping. Use a new output directory.")


def _atomic_write_text(path: Path, content: str) -> None:
    """Replace the destination only after a complete write on the same filesystem."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _code_identity() -> Dict[str, Any]:
    root = Path(__file__).resolve().parent
    files = [root / name for name in (
        "eval_multitask_panel.py", "physics_eval.py", "spatial_baselines.py",
        "spatial_mmps_observation.py", "dataset.py", "spatial_eval.py"
    )]
    files += sorted((root / "model").glob("*.py"), key=lambda p: p.name)
    files += sorted((root / "training").glob("*.py"), key=lambda p: p.name)
    digest = hashlib.sha256()
    for path in files:
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(bytes.fromhex(_sha256_file(path)))
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"git_commit": revision, "source_sha256": digest.hexdigest()}


def _observation_identity(ops: List[SpatialObservation], spec: Dict[str, Any]) -> str:
    """Hash ordered observation layouts, including per-frame masks."""
    digest = hashlib.sha256()
    for op in ops:
        if spec["family"] == "sensors":
            digest.update(np.asarray(op._sensor_indices_cpu, dtype="<i8").tobytes())
        elif spec["family"] == "inpaint":
            digest.update(op.mask().numpy().tobytes())
        else:
            digest.update(str(op.scale).encode("ascii") + b"\0")
    return digest.hexdigest()


def _apply_obs_noise(obs: torch.Tensor, noise_frac: float, norm_std: float, seed: int) -> torch.Tensor:
    if noise_frac <= 0.0:
        return obs
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(obs.shape, generator=g, dtype=obs.dtype).to(obs.device)
    return obs + noise * (float(noise_frac) * float(norm_std))


def _apply_batch_obs_noise(
    obs: torch.Tensor, noise_frac: float, norm_std: float, seed: int, start: int = 0
) -> torch.Tensor:
    """Use the same per-frame CPU random streams as single-frame baselines."""
    if noise_frac <= 0.0:
        return obs
    return torch.cat([
        _apply_obs_noise(obs[i:i + 1], noise_frac, norm_std, seed + start + i)
        for i in range(len(obs))
    ], dim=0)


def _eval_classical(
    spec: Dict[str, Any],
    ops: List[SpatialObservation],
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    norm_std: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Tuple[Dict[str, Any], np.ndarray]]:
    lo, hi = train_range
    span = hi - lo
    fam = spec["family"]
    gt_n = torch.from_numpy(((gt_k - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
    reg_mask = _inpaint_region_mask(ops, len(gt_k))
    out: Dict[str, Tuple[Dict[str, Any], np.ndarray]] = {}

    if fam == "sr":
        op = ops[0]
        obs = op.measure(gt_n)
        _sync(device)
        t0 = perf_counter()
        pred_n = op.project(interpolate(obs, op, "bicubic"), obs)
        _sync(device)
        spf = (perf_counter() - t0) / len(gt_k)
        pred_k = (pred_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32)
        m = summarize_field_metrics(pred_k, gt_k, pred_d1=pred_k, cases=cases, train_range=train_range, iou_thresh=1200.0, seconds_per_draw_frame=spf)
        out["bicubic"] = (m, pred_k)
        return out

    if fam == "sensors":
        for method in ("voronoi", "idw"):
            preds = []
            _sync(device)
            t0 = perf_counter()
            for i in range(len(gt_k)):
                op = ops[i]
                obs = _apply_obs_noise(op.measure(gt_n[i : i + 1]), spec["noise"], norm_std, seed + 5000 + i)
                pred_n = op.project(interpolate(obs, op, method), obs)
                preds.append((pred_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))
            _sync(device)
            spf = (perf_counter() - t0) / len(gt_k)
            pred_k = np.concatenate(preds, axis=0)
            m = summarize_field_metrics(pred_k, gt_k, pred_d1=pred_k, cases=cases, train_range=train_range, iou_thresh=1200.0, seconds_per_draw_frame=spf)
            out[method] = (m, pred_k)
        return out

    # inpaint
    method = "nearest" if spec["variant"] == "stripe" else "harmonic"
    preds = []
    _sync(device)
    t0 = perf_counter()
    for i in range(len(gt_k)):
        op = ops[i]
        obs = op.measure(gt_n[i : i + 1])
        pred_n = op.project(interpolate(obs, op, method), obs)
        preds.append((pred_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))
    _sync(device)
    spf = (perf_counter() - t0) / len(gt_k)
    pred_k = np.concatenate(preds, axis=0)
    m = summarize_field_metrics(
        pred_k, gt_k, pred_d1=pred_k, cases=cases, train_range=train_range, iou_thresh=1200.0, seconds_per_draw_frame=spf, region_mask=reg_mask
    )
    out[method] = (m, pred_k)
    return out


@torch.no_grad()
def _eval_deterministic_model(
    model: torch.nn.Module,
    spec: Dict[str, Any],
    ops: List[SpatialObservation],
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    norm_std: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], np.ndarray]:
    lo, hi = train_range
    span = hi - lo
    fam = spec["family"]
    reg_mask = _inpaint_region_mask(ops, len(gt_k))
    model.eval()
    preds = []
    _sync(device)
    t0 = perf_counter()

    if fam == "sr":
        op = ops[0]
        for start in range(0, len(gt_k), batch_size):
            chunk = gt_k[start : start + batch_size]
            gt_n = torch.from_numpy(((chunk - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
            obs = op.measure(gt_n)
            proj_n = op.project(model(obs, op), obs)
            preds.append((proj_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))
    else:
        for i in range(len(gt_k)):
            op = ops[i]
            gt_n = torch.from_numpy(((gt_k[i : i + 1] - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
            obs = _apply_obs_noise(op.measure(gt_n), spec["noise"], norm_std, seed + 5000 + i)
            proj_n = op.project(model(obs, op), obs)
            preds.append((proj_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))

    _sync(device)
    spf = (perf_counter() - t0) / len(gt_k)
    pred_k = np.concatenate(preds, axis=0)
    m = summarize_field_metrics(
        pred_k, gt_k, pred_d1=pred_k, cases=cases, train_range=train_range, iou_thresh=1200.0, seconds_per_draw_frame=spf, region_mask=reg_mask
    )
    return m, pred_k


def _eval_adap_dps_task(
    agent: Any,
    spec: Dict[str, Any],
    ops: List[SpatialObservation],
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    norm_std: float,
    *,
    batch_size: int,
    steps: int,
    draws: int,
    dps_weight: float,
    gmax: int,
    seed: int,
    use_bf16: bool,
    device: torch.device,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = agent.field_ranges["T"]
    span = hi - lo
    n = len(gt_k)
    fam = spec["family"]
    reg_mask = _inpaint_region_mask(ops, n)

    all_draws = np.zeros((draws, n, gt_k.shape[1], gt_k.shape[2]), dtype=np.float32)
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    _sync(device)
    t0 = perf_counter()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = end - start
        gt_n = torch.from_numpy(((gt_k[start:end] - lo) / span).astype(np.float32)).unsqueeze(1).to(device)

        if fam == "sr" or (fam == "sensors" and spec["fixed8"]) or (fam == "inpaint" and spec["variant"] == "center"):
            op = ops[0]
            obs = _apply_batch_obs_noise(op.measure(gt_n), spec["noise"], norm_std, seed + 5000, start)
            measure_fn = op.measure
            project_fn = op.project
        elif fam == "sensors":
            idx_batch = torch.stack(
                [torch.tensor(ops[i]._sensor_indices_cpu, dtype=torch.long) for i in range(start, end)], dim=0
            ).to(device)  # [B, K]
            obs = torch.gather(gt_n.flatten(2).squeeze(1), 1, idx_batch)  # [B, K]
            obs = _apply_batch_obs_noise(obs, spec["noise"], norm_std, seed + 5000, start)

            def measure_fn(field: torch.Tensor, _idx: torch.Tensor = idx_batch) -> torch.Tensor:
                return torch.gather(field.flatten(2).squeeze(1), 1, _idx)

            def project_fn(field: torch.Tensor, ob: torch.Tensor, _idx: torch.Tensor = idx_batch) -> torch.Tensor:
                flat = field.flatten(2).clone()
                flat[:, 0].scatter_(1, _idx, ob)
                return flat.reshape_as(field)
        else:
            mask_batch = torch.cat([ops[i].mask().to(device) for i in range(start, end)], dim=0)  # [B, 1, H, W]
            zero = torch.zeros((), dtype=gt_n.dtype, device=device)
            obs = torch.where(mask_batch, gt_n, zero)

            def measure_fn(field: torch.Tensor, _m: torch.Tensor = mask_batch) -> torch.Tensor:
                return torch.where(_m, field, torch.zeros((), dtype=field.dtype, device=field.device))

            def project_fn(field: torch.Tensor, ob: torch.Tensor, _m: torch.Tensor = mask_batch) -> torch.Tensor:
                return torch.where(_m, ob, field)

        for d in range(draws):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                raw_n, _ = agent.sample_adap_dps(
                    obs,
                    measure_fn,
                    project_fn=None,
                    steps=steps,
                    dps_weight=dps_weight,
                    guidance_max_timestep=gmax,
                    channel_balance=True,
                    seed=seed + d * 1000 + start,
                )
            proj_n = project_fn(raw_n.float(), obs)
            proj_k = agent.denormalize(proj_n).squeeze(1).cpu().numpy()
            all_draws[d, start:end] = proj_k.astype(np.float32)
        if n >= 15:
            print(f"[{spec['token']}] Adap-DPS {end}/{n} frames, {draws} draws, {perf_counter()-t0:.1f}s", flush=True)

    _sync(device)
    seconds_per_frame = (perf_counter() - t0) / n
    spf = seconds_per_frame / draws
    pred_mean = all_draws.mean(axis=0).astype(np.float32)
    pred_d1 = all_draws[0]
    pred_std = all_draws.std(axis=0).astype(np.float32) if draws > 1 else None

    m = summarize_field_metrics(
        pred_mean,
        gt_k,
        pred_d1=pred_d1,
        cases=cases,
        train_range=train_range,
        iou_thresh=1200.0,
        seconds_per_draw_frame=spf,
        region_mask=reg_mask,
        pred_std=pred_std,
    )
    m["seconds_per_frame"] = float(seconds_per_frame)
    return m, pred_mean, pred_d1, (pred_std if pred_std is not None else np.zeros_like(pred_mean))


def _format_summary_md(results: Dict[str, Any]) -> str:
    n = results["n_samples"]
    lines = [
        f"# 多任务统一重建基准评测汇总（N = {n} 帧，mean ± std）",
        "",
        "| 任务 | 方法 | RMSE [K] | 区域 RMSE [K] | GradMAE [K] | FrontRMSE [K] | SSIM | HF Ret (d1/mean) | 耗时 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tok, methods in results["tasks"].items():
        first = True
        for mname, m in methods.items():
            t_col = f"**`{tok}`**" if first else ""
            first = False
            reg = f"{m['region_rmse_k']['mean']:.2f}" if "region_rmse_k" in m else "—"
            spf = m["seconds_per_draw_frame"]
            total = m.get("seconds_per_frame", spf)
            t_str = f"{total*1000:.2f} ms/frame" if total < 0.05 else f"{total:.2f} s/frame"
            hf_ret = f"{m['hf_power_retention_d1_pct']['mean']:.1f}% / {m['hf_power_retention_mean_pct']['mean']:.1f}%"
            lines.append(
                f"| {t_col} | `{mname}` "
                f"| {m['rmse_k']['mean']:.2f} ± {m['rmse_k']['std']:.2f} "
                f"| {reg} "
                f"| {m['grad_mae_k']['mean']:.2f} "
                f"| {m['flame_front_rmse_k']['mean']:.2f} "
                f"| {m['ssim']['mean']:.4f} "
                f"| {hf_ret} "
                f"| {t_str} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Unified multi-task evaluator (SR + sparse sensors + inpainting).")
    p.add_argument("--npz", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--panel", choices=("test9", "test45", "test135", "full"), default="test135")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--shared-mask", action="store_true", help="Reuse one random mask/sensor layout across all frames.")
    p.add_argument("--prior-ckpt", default=None)
    p.add_argument("--unet-sr-dir", default=None)
    p.add_argument("--unet-sensors-ckpt", default=None)
    p.add_argument("--unet-inpaint-ckpt", default=None)
    p.add_argument("--fno-sr-ckpt", default=None, help="Single 4x SpatialFNO checkpoint evaluated zero-shot across scales.")
    p.add_argument("--fno-sensors-ckpt", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch-size", type=int, default=15)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--dps-weight", type=float, default=0.30)
    p.add_argument("--guidance-max-timestep", type=int, default=950)
    p.add_argument("--norm-std", type=float, default=0.15, help="Normalized std used to scale sensor noise when --prior-ckpt is omitted.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--save-fields", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    md_path = out_dir / "summary.md"

    gt_k, cases, slices, frames, train_range = _load_panel(args.npz, args.data_root, args.panel, args.max_samples)
    task_tokens = [s.strip() for s in args.tasks.split(",") if s.strip()]
    task_specs = [parse_task_token(tok) for tok in task_tokens]

    if args.batch_size < 1 or args.steps < 1 or args.draws < 1:
        p.error("--batch-size, --steps and --draws must be positive")
    if len(set(task_tokens)) != len(task_tokens) or not task_tokens or len(gt_k) == 0:
        p.error("Tasks must be unique and the panel must contain samples")
    checkpoints: Dict[str, Any] = {}
    agent = None
    norm_std = float(args.norm_std)
    if args.prior_ckpt:
        from training.FlameAgent import FlameAgent

        agent, prior_ckpt = FlameAgent.from_checkpoint(args.prior_ckpt, device=device)
        checkpoints["prior"] = _checkpoint_identity(args.prior_ckpt, prior_ckpt)
        del prior_ckpt
        if tuple(agent.fields) != ("T",):
            raise ValueError("The multi-task temperature panel requires a T-only prior")
        if not np.allclose(agent.field_ranges["T"], train_range, rtol=1e-6, atol=1e-4):
            raise ValueError("Prior and panel temperature normalization ranges differ")
        if agent.channel_stats and "T" in agent.channel_stats:
            norm_std = float(agent.channel_stats["T"]["norm_std"])

    def _load_fno(ckpt_path: Optional[str], task_name: str) -> Optional[SpatialFNO]:
        if not ckpt_path:
            return None
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        checkpoints[f"fno_{task_name}"] = _checkpoint_identity(ckpt_path, ck)
        m = SpatialFNO(
            task_name,
            modes1=int(ck.get("modes", 24)),
            modes2=int(ck.get("modes", 24)),
            width=int(ck.get("width", 64)),
            n_layers=int(ck.get("n_layers", 4)),
        ).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return m

    def _load_spatial_unet(ckpt_path: Optional[str | Path], task_name: str) -> Optional[SpatialUNet]:
        if not ckpt_path:
            return None
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        base_ch = int(ck.get("base_channels", ck.get("unet_channels", 32)))
        state_dict = ck.get("state_dict", ck.get("weights"))
        m = SpatialUNet(task_name, base_channels=base_ch).to(device)
        m.load_state_dict(state_dict)
        m.eval()
        return m

    fno_sr = _load_fno(args.fno_sr_ckpt, "sr")
    fno_sensors = _load_fno(args.fno_sensors_ckpt, "sensors")
    unet_sensors = _load_spatial_unet(args.unet_sensors_ckpt, "sensors")
    unet_inpaint = _load_spatial_unet(args.unet_inpaint_ckpt, "inpaint")

    if args.unet_sr_dir:
        for scale in sorted({spec["scale"] for spec in task_specs if spec["family"] == "sr"}):
            path = Path(args.unet_sr_dir) / f"unet_sr_{scale}x.pt"
            checkpoints[f"unet_sr_{scale}x"] = _checkpoint_identity(path)
    for name, path in (("unet_sensors", args.unet_sensors_ckpt), ("unet_inpaint", args.unet_inpaint_ckpt)):
        if path:
            checkpoints[name] = _checkpoint_identity(path)

    task_ops = {
        spec["token"]: _build_ops_for_task(spec, len(gt_k), shared_mask=args.shared_mask, seed=args.seed)
        for spec in task_specs
    }
    gt_bytes = np.ascontiguousarray(gt_k)
    provenance = {
        "schema_version": 1,
        "checkpoints": checkpoints,
        "samples": {
            "sha256": hashlib.sha256(gt_bytes.tobytes()).hexdigest(),
            "shape": list(gt_bytes.shape),
            "dtype": str(gt_bytes.dtype),
            "metadata": [
                {"case": str(case), "slice": str(sl), "frame": int(frame)}
                for case, sl, frame in zip(cases, slices, frames)
            ],
        },
        "config": {
            "panel": args.panel, "tasks": task_tokens, "train_range": list(train_range),
            "steps": args.steps, "draws": args.draws, "dps_weight": args.dps_weight,
            "guidance_max_timestep": args.guidance_max_timestep, "batch_size": args.batch_size,
            "seed": args.seed, "shared_mask": args.shared_mask, "norm_std": norm_std,
            "bf16": args.bf16, "device": str(device), "save_fields": args.save_fields,
        },
        "observation": {
            "noise_seed": "seed + 5000 + sample_index, CPU torch.Generator per frame",
            "layout_sha256": {
                spec["token"]: _observation_identity(task_ops[spec["token"]], spec)
                for spec in task_specs
            },
        },
        "code": _code_identity(),
        "runtime": {
            "torch": str(torch.__version__), "numpy": str(np.__version__), "scipy": version("scipy"),
            "diffusers": version("diffusers") if agent is not None else None,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
    }
    if res_path.is_file():
        if not args.resume:
            raise FileExistsError(f"{res_path} already exists. Use --resume or a new output directory.")
        results = json.loads(res_path.read_text(encoding="utf-8"))
        _validate_resume(results, provenance)
    else:
        results = {
            "device": str(device),
            "n_samples": len(gt_k),
            "train_range": list(train_range),
            "steps": args.steps,
            "draws": args.draws,
            "dps_weight": args.dps_weight,
            "provenance": provenance,
            "tasks": {},
        }

    def _save() -> None:
        _atomic_write_text(res_path, json.dumps(results, indent=2, allow_nan=False))
        _atomic_write_text(md_path, _format_summary_md(results))

    for spec in task_specs:
        tok = spec["token"]
        t_dict = results["tasks"].setdefault(tok, {})
        ops = task_ops[tok]

        # Classical baselines
        if not any(k in t_dict for k in ("bicubic", "voronoi", "idw", "harmonic", "nearest")):
            cl_out = _eval_classical(spec, ops, gt_k, cases, train_range, norm_std, args.seed, device)
            for cname, (cm, cpred) in cl_out.items():
                t_dict[cname] = cm
                if args.save_fields:
                    np.savez_compressed(out_dir / f"fields_{tok}_{cname}.npz", gt_k=gt_k, pred_k=cpred)
                print(f"[{tok:24s} | {cname:10s}] RMSE={cm['rmse_k']['mean']:.2f} K | GradMAE={cm['grad_mae_k']['mean']:.2f}", flush=True)
            _save()

        # Optional deterministic SR models
        if spec["family"] == "sr":
            if args.unet_sr_dir:
                uck = Path(args.unet_sr_dir) / f"unet_sr_{spec['scale']}x.pt"
                if uck.is_file() and "unet" not in t_dict:
                    um = _load_spatial_unet(uck, "sr")
                    assert um is not None
                    m, pred = _eval_deterministic_model(um, spec, ops, gt_k, cases, train_range, norm_std, args.batch_size, args.seed, device)
                    t_dict["unet"] = m
                    if args.save_fields:
                        np.savez_compressed(out_dir / f"fields_{tok}_unet.npz", gt_k=gt_k, pred_k=pred)
                    _save()
            if fno_sr is not None and "fno_4x_zeroshot" not in t_dict:
                m, pred = _eval_deterministic_model(fno_sr, spec, ops, gt_k, cases, train_range, norm_std, args.batch_size, args.seed, device)
                t_dict["fno_4x_zeroshot"] = m
                if args.save_fields:
                    np.savez_compressed(out_dir / f"fields_{tok}_fno.npz", gt_k=gt_k, pred_k=pred)
                _save()

        # Optional deterministic Sensors models
        if spec["family"] == "sensors":
            if unet_sensors is not None and "unet_sensors" not in t_dict:
                m, pred = _eval_deterministic_model(unet_sensors, spec, ops, gt_k, cases, train_range, norm_std, args.batch_size, args.seed, device)
                t_dict["unet_sensors"] = m
                if args.save_fields:
                    np.savez_compressed(out_dir / f"fields_{tok}_unet.npz", gt_k=gt_k, pred_k=pred)
                _save()
            if fno_sensors is not None and "fno_sensors" not in t_dict:
                m, pred = _eval_deterministic_model(fno_sensors, spec, ops, gt_k, cases, train_range, norm_std, args.batch_size, args.seed, device)
                t_dict["fno_sensors"] = m
                if args.save_fields:
                    np.savez_compressed(out_dir / f"fields_{tok}_fno.npz", gt_k=gt_k, pred_k=pred)
                _save()

        # Optional deterministic Inpaint U-Net
        if spec["family"] == "inpaint" and unet_inpaint is not None and "unet_inpaint" not in t_dict:
            m, pred = _eval_deterministic_model(unet_inpaint, spec, ops, gt_k, cases, train_range, norm_std, args.batch_size, args.seed, device)
            t_dict["unet_inpaint"] = m
            if args.save_fields:
                np.savez_compressed(out_dir / f"fields_{tok}_unet.npz", gt_k=gt_k, pred_k=pred)
            _save()

        # Shared Unconditional FlameDiff + Adap-DPS
        if agent is not None and "adap_dps" not in t_dict:
            m, pm, pd1, pstd = _eval_adap_dps_task(
                agent,
                spec,
                ops,
                gt_k,
                cases,
                train_range,
                norm_std,
                batch_size=args.batch_size,
                steps=args.steps,
                draws=args.draws,
                dps_weight=args.dps_weight,
                gmax=args.guidance_max_timestep,
                seed=args.seed,
                use_bf16=args.bf16,
                device=device,
            )
            t_dict["adap_dps"] = m
            if args.save_fields:
                np.savez_compressed(out_dir / f"fields_{tok}_adap_dps.npz", gt_k=gt_k, pred_mean_k=pm, pred_d1_k=pd1, pred_std_k=pstd)
            print(
                f"[{tok:24s} | adap_dps  ] RMSE={m['rmse_k']['mean']:.2f} K | GradMAE={m['grad_mae_k']['mean']:.2f} | "
                f"HF_Ret={m['hf_power_retention_d1_pct']['mean']:.1f}%",
                flush=True,
            )
            _save()

    print(f"Done. Multi-task results saved to {res_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
