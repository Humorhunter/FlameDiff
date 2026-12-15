#!/usr/bin/env python3
"""Train and evaluate 2D Fourier Neural Operator (FNO2d) baselines for FlameDiff.

Supports two modes under the strict leak-free temporal split:
  - train: frames [0, 130)  (5,850 frames across 9 cases x 5 slices)
  - val:   frames [140, 160) (900 frames)
  - test:  frames [170, 200) (test9 / test45 / test135 / full)

Modes:
  1. ``--mode sr``:
     Trains a single 4x SpatialFNO (``fno_sr_4x.pt``) and evaluates zero-shot
     cross-scale super-resolution across 2x, 4x, 8x, and 16x. Optionally pass
     ``--train-all-scales`` to also train dedicated per-scale FNOs as upper bounds.
  2. ``--mode sensors``:
     Trains ``SpatialFNO("sensors")`` on 1.5% random Voronoi sensors (737 pts,
     Wu, Liang & Luo 2025 protocol) and evaluates OOD sparsity & noise sweeps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from dataset import FlameDiffDataset, compute_train_stats
from model.FNO2d import SpatialFNO
from physics_eval import summarize_field_metrics
from spatial_mmps_observation import DEFAULT_SENSOR_COORDS_XY, SpatialObservation
from training.config_utils import resolve_device


def _gradient_l1_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dy = ((prediction[..., 1:, :] - prediction[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])).abs()
    dx = ((prediction[..., :, 1:] - prediction[..., :, :-1]) - (target[..., :, 1:] - target[..., :, :-1])).abs()
    return 0.5 * (dy.mean() + dx.mean())


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _load_split_tensor(
    data_root: str,
    split: str,
    frame_range: Tuple[int, int],
    train_range: Tuple[float, float],
    max_samples: Optional[int] = None,
) -> Tuple[torch.Tensor, List[str]]:
    ds = FlameDiffDataset(
        data_root,
        fields=("T",),
        split=split,
        frame_range=frame_range,
        field_ranges={"T": train_range},
        normalize=True,
    )
    n = len(ds) if max_samples is None else min(len(ds), int(max_samples))
    arr = torch.stack([ds[i] for i in range(n)], dim=0)
    cases = [ds.sample_meta(i)["case"] for i in range(n)]
    return arr, cases


def _load_eval_panel(
    data_root: str,
    panel: str,
    train_range: Tuple[float, float],
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, List[str]]:
    ds = FlameDiffDataset(data_root, fields=("T",), split="test", frame_range=(170, 200), normalize=False)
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
    if max_samples is not None and max_samples > 0:
        indices = indices[:max_samples]
    gt_k = np.stack([ds[i].squeeze(0).numpy() for i in indices], axis=0).astype(np.float32)
    cases = [ds.sample_meta(i)["case"] for i in indices]
    return gt_k, cases


def train_fno_sr(
    scale: int,
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    modes: int,
    width: int,
    n_layers: int,
    grad_weight: float,
    ckpt_path: Path,
) -> SpatialFNO:
    op = SpatialObservation("sr", sr_scale=scale)
    model = SpatialFNO("sr", modes1=modes, modes2=modes, width=width, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.01)

    train_loader = DataLoader(TensorDataset(train_x), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(val_x), batch_size=batch_size, shuffle=False)

    use_amp = device.type == "cuda"
    cc_major = torch.cuda.get_device_capability(device)[0] if use_amp else 0
    amp_dtype = torch.bfloat16 if (use_amp and cc_major >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    best_val = float("inf")
    best_state = None
    best_ep = 0
    t0 = perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device, non_blocking=True)
            obs = op.measure(batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                pred = model(obs, op)
                loss = F.mse_loss(pred, batch)
                if grad_weight > 0:
                    loss = loss + grad_weight * _gradient_l1_loss(pred, batch)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tr_loss += float(loss.item()) * batch.shape[0]
        sched.step()
        tr_loss /= len(train_x)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device, non_blocking=True)
                obs = op.measure(batch)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    pred = model(obs, op)
                    loss = F.mse_loss(pred, batch)
                va_loss += float(loss.item()) * batch.shape[0]
        va_loss /= len(val_x)

        if va_loss < best_val:
            best_val = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[FNO-SR {scale}x] ep {ep:02d}/{epochs} | train={tr_loss:.6f} | "
                f"val_mse={va_loss:.6f} (best={best_val:.6f} @ ep{best_ep}) | {perf_counter()-t0:.1f}s",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "task": "sr",
            "scale": scale,
            "modes": modes,
            "width": width,
            "n_layers": n_layers,
            "best_epoch": best_ep,
            "best_val_mse": best_val,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    return model


def _build_voronoi_layout_pool(
    n_layouts: int,
    sparsity: float,
    height: int = 192,
    width: int = 256,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute a pool of random sparse sensor layouts + Voronoi NN indices for fast GPU training."""
    total = height * width
    k = max(1, min(total, int(round(sparsity * total))))
    yy, xx = np.mgrid[0:height, 0:width]
    grid_pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float64)
    rng = np.random.default_rng(seed)

    sensor_flat_list = []
    vor_idx_list = []
    mask_list = []
    for _ in range(n_layouts):
        flat_idx = np.sort(rng.choice(total, size=k, replace=False))
        coords = np.stack([flat_idx % width, flat_idx // width], axis=-1).astype(np.float64)
        _, nn_idx = cKDTree(coords).query(grid_pts, k=1)
        m = np.zeros((1, height, width), dtype=np.float32)
        m.reshape(-1)[flat_idx] = 1.0
        sensor_flat_list.append(torch.from_numpy(flat_idx.astype(np.int64)))
        vor_idx_list.append(torch.from_numpy(nn_idx.astype(np.int64)))
        mask_list.append(torch.from_numpy(m))
    return torch.stack(sensor_flat_list, dim=0), torch.stack(vor_idx_list, dim=0), torch.stack(mask_list, dim=0)


def train_fno_sensors(
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    modes: int,
    width: int,
    n_layers: int,
    grad_weight: float,
    sparsity: float,
    n_layouts: int,
    ckpt_path: Path,
) -> SpatialFNO:
    model = SpatialFNO("sensors", modes1=modes, modes2=modes, width=width, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.01)

    s_flat, v_idx, masks = _build_voronoi_layout_pool(n_layouts, sparsity, seed=1234)
    s_flat = s_flat.to(device)
    v_idx = v_idx.to(device)
    masks = masks.to(device)

    train_loader = DataLoader(TensorDataset(train_x), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(val_x), batch_size=batch_size, shuffle=False)

    use_amp = device.type == "cuda"
    cc_major = torch.cuda.get_device_capability(device)[0] if use_amp else 0
    amp_dtype = torch.bfloat16 if (use_amp and cc_major >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    best_val = float("inf")
    best_state = None
    best_ep = 0
    t0 = perf_counter()

    def _run_batch(batch: torch.Tensor, layout_id: int) -> torch.Tensor:
        b, _, h, w = batch.shape
        vals = batch.flatten(2).index_select(2, s_flat[layout_id])  # [B, 1, K]
        vor = vals.index_select(2, v_idx[layout_id]).reshape(b, 1, h, w)
        known = masks[layout_id].unsqueeze(0).expand(b, 1, h, w)
        pred_res = model.fno(torch.cat((vor, known), dim=1))
        return (vor + pred_res) if model.residual else pred_res

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for step, (batch,) in enumerate(train_loader):
            batch = batch.to(device, non_blocking=True)
            lid = (ep * 1000 + step) % n_layouts
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                pred = _run_batch(batch, lid)
                loss = F.mse_loss(pred, batch)
                if grad_weight > 0:
                    loss = loss + grad_weight * _gradient_l1_loss(pred, batch)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tr_loss += float(loss.item()) * batch.shape[0]
        sched.step()
        tr_loss /= len(train_x)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for step, (batch,) in enumerate(val_loader):
                batch = batch.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    pred = _run_batch(batch, step % min(8, n_layouts))
                    loss = F.mse_loss(pred, batch)
                va_loss += float(loss.item()) * batch.shape[0]
        va_loss /= len(val_x)

        if va_loss < best_val:
            best_val = va_loss
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[FNO-Sensors s={sparsity*100:.2f}%] ep {ep:02d}/{epochs} | train={tr_loss:.6f} | "
                f"val_mse={va_loss:.6f} (best={best_val:.6f} @ ep{best_ep}) | {perf_counter()-t0:.1f}s",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "task": "sensors",
            "train_sparsity": sparsity,
            "modes": modes,
            "width": width,
            "n_layers": n_layers,
            "best_epoch": best_ep,
            "best_val_mse": best_val,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    return model


@torch.no_grad()
def evaluate_fno_sr(
    model: SpatialFNO,
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    scale: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    lo, hi = train_range
    span = hi - lo
    op = SpatialObservation("sr", sr_scale=scale)
    model.eval()
    preds = []
    _sync(device)
    t0 = perf_counter()
    for start in range(0, len(gt_k), batch_size):
        chunk = gt_k[start : start + batch_size]
        gt_n = torch.from_numpy(((chunk - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
        obs = op.measure(gt_n)
        proj_n = op.project(model(obs, op), obs)
        preds.append((proj_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))
    _sync(device)
    spf = (perf_counter() - t0) / len(gt_k)
    pred_k = np.concatenate(preds, axis=0)
    return summarize_field_metrics(
        pred_k, gt_k, pred_d1=pred_k, cases=cases, train_range=train_range, iou_thresh=1200.0, seconds_per_draw_frame=spf
    )


@torch.no_grad()
def evaluate_fno_sensors(
    model: SpatialFNO,
    gt_k: np.ndarray,
    cases: List[str],
    train_range: Tuple[float, float],
    norm_std: float,
    *,
    num_sensors: Optional[int],
    fixed8: bool,
    noise_frac: float,
    device: torch.device,
    seed: int = 0,
) -> Dict[str, Any]:
    lo, hi = train_range
    span = hi - lo
    model.eval()
    preds = []
    _sync(device)
    t0 = perf_counter()
    for i in range(len(gt_k)):
        if fixed8:
            op = SpatialObservation("sensors", sensor_coords_xy=DEFAULT_SENSOR_COORDS_XY)
        else:
            op = SpatialObservation.from_random_sensors(num_sensors=num_sensors, seed=seed + i)
        gt_n = torch.from_numpy(((gt_k[i : i + 1] - lo) / span).astype(np.float32)).unsqueeze(1).to(device)
        obs = op.measure(gt_n)
        if noise_frac > 0.0:
            g = torch.Generator(device="cpu").manual_seed(seed + 10000 + i)
            obs = obs + torch.randn(obs.shape, generator=g, dtype=obs.dtype).to(device) * (noise_frac * norm_std)
        proj_n = op.project(model(obs, op), obs)
        preds.append((proj_n.squeeze(1).cpu().numpy() * span + lo).astype(np.float32))
    _sync(device)
    spf = (perf_counter() - t0) / len(gt_k)
    pred_k = np.concatenate(preds, axis=0)
    return summarize_field_metrics(
        pred_k, gt_k, pred_d1=pred_k, cases=cases, train_range=train_range, iou_thresh=1200.0, seconds_per_draw_frame=spf
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Train & evaluate FNO2d baselines for SR and sparse sensors.")
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", choices=("sr", "sensors"), default="sr")
    p.add_argument("--scales", default="2,4,8,16")
    p.add_argument("--train-all-scales", action="store_true", help="In SR mode, also train per-scale FNOs in addition to 4x zero-shot.")
    p.add_argument("--sparsity", type=float, default=0.015, help="Training sensor sparsity (default 1.5%%).")
    p.add_argument("--n-layouts", type=int, default=64, help="Pool size of random sensor layouts during training.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--modes", type=int, default=24)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--grad-weight", type=float, default=0.05)
    p.add_argument("--panel", choices=("test9", "test45", "test135", "full"), default="test135")
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, stats = compute_train_stats(args.data_root, fields=("T",), train_frames=(0, 130))
    train_range = (float(stats["T"]["min"]), float(stats["T"]["max"]))
    norm_std = float(stats["T"]["norm_std"])

    train_x, _ = _load_split_tensor(args.data_root, "train", (0, 130), train_range, max_samples=args.max_train)
    val_x, _ = _load_split_tensor(args.data_root, "val", (140, 160), train_range, max_samples=args.max_val)
    gt_k, cases = _load_eval_panel(args.data_root, args.panel, train_range, max_samples=args.max_samples)
    print(f"Device={device} | mode={args.mode} | train={tuple(train_x.shape)} | val={tuple(val_x.shape)} | eval={len(gt_k)}", flush=True)

    results: Dict[str, Any] = {
        "mode": args.mode,
        "panel": args.panel,
        "n_samples": len(gt_k),
        "train_range": list(train_range),
        "fno_config": {"modes": args.modes, "width": args.width, "n_layers": args.n_layers},
    }

    if args.mode == "sr":
        scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]
        fno4 = train_fno_sr(
            4,
            train_x,
            val_x,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            modes=args.modes,
            width=args.width,
            n_layers=args.n_layers,
            grad_weight=args.grad_weight,
            ckpt_path=out_dir / "fno_sr_4x.pt",
        )
        results["zero_shot_from_4x"] = {}
        for sc in scales:
            m = evaluate_fno_sr(fno4, gt_k, cases, train_range, sc, max(args.batch_size, 15), device)
            results["zero_shot_from_4x"][f"{sc}x"] = m
            print(
                f"[FNO4x -> {sc:2d}x] RMSE={m['rmse_k']['mean']:.2f} K | GradMAE={m['grad_mae_k']['mean']:.2f} | "
                f"HF_Ret={m['hf_power_retention_d1_pct']['mean']:.1f}%",
                flush=True,
            )

        if args.train_all_scales:
            results["dedicated"] = {}
            for sc in scales:
                if sc == 4:
                    results["dedicated"]["4x"] = results["zero_shot_from_4x"]["4x"]
                    continue
                m_sc = train_fno_sr(
                    sc,
                    train_x,
                    val_x,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    modes=args.modes,
                    width=args.width,
                    n_layers=args.n_layers,
                    grad_weight=args.grad_weight,
                    ckpt_path=out_dir / f"fno_sr_{sc}x.pt",
                )
                m = evaluate_fno_sr(m_sc, gt_k, cases, train_range, sc, max(args.batch_size, 15), device)
                results["dedicated"][f"{sc}x"] = m
                print(
                    f"[FNO {sc:2d}x ded]  RMSE={m['rmse_k']['mean']:.2f} K | GradMAE={m['grad_mae_k']['mean']:.2f} | "
                    f"HF_Ret={m['hf_power_retention_d1_pct']['mean']:.1f}%",
                    flush=True,
                )
    else:
        fno_s = train_fno_sensors(
            train_x,
            val_x,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            modes=args.modes,
            width=args.width,
            n_layers=args.n_layers,
            grad_weight=args.grad_weight,
            sparsity=args.sparsity,
            n_layouts=args.n_layouts,
            ckpt_path=out_dir / "fno_sensors.pt",
        )
        suites = [
            ("rand737_clean", 737, False, 0.0),
            ("rand246_clean", 246, False, 0.0),
            ("rand49_clean", 49, False, 0.0),
            ("fixed8_clean", None, True, 0.0),
            ("rand246_noise10", 246, False, 0.10),
            ("rand246_noise30", 246, False, 0.30),
            ("rand246_noise50", 246, False, 0.50),
        ]
        results["sensors_eval"] = {}
        for name, k, f8, nf in suites:
            m = evaluate_fno_sensors(
                fno_s, gt_k, cases, train_range, norm_std, num_sensors=k, fixed8=f8, noise_frac=nf, device=device
            )
            results["sensors_eval"][name] = m
            print(
                f"[FNO-Sensors {name:16s}] RMSE={m['rmse_k']['mean']:.2f} K | GradMAE={m['grad_mae_k']['mean']:.2f} | "
                f"HF_Ret={m['hf_power_retention_d1_pct']['mean']:.1f}%",
                flush=True,
            )

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved FNO results to {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
