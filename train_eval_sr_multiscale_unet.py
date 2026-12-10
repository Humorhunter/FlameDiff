#!/usr/bin/env python3
"""Train and evaluate dedicated supervised single-field (T) U-Net baselines across 2x, 4x, 8x, 16x SR.

Strict leak-free temporal split:
  - train: frames [0, 130)  (5,850 frames across 9 cases x 5 slices)
  - val:   frames [140, 160)
  - test9: 9 cases x slice 2 x frame 185 (identical to all FlameDiff benchmarks)

Outputs:
  - unet_sr_{2x,4x,8x,16x}.pt checkpoints
  - unet_sr_2x_16x_test9.json (RMSE, MAE, Grad MAE, SSIM, 1000K/1200K IoU, Obs RMSE, HF% energy ratio)
  - unet_sr_2x_16x_test9_fields.npz (reconstructed T fields in Kelvin for side-by-side visualization)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from spatial import _gradient_l1_loss
from spatial_baselines import SpatialUNet
from spatial_data import TemperatureData
from spatial_eval import _frame_metrics
from spatial_mmps_observation import SpatialObservation

TEST9_INDICES = [75, 225, 375, 525, 675, 825, 975, 1125, 1275]


def hf_energy_ratio(field_2d: np.ndarray) -> float:
    x = np.asarray(field_2d, dtype=np.float64)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft2(x)) ** 2
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.rfftfreq(x.shape[1])[None, :]
    kr = np.sqrt(fy * fy + fx * fx)
    total = float(spec.sum())
    return float(spec[kr >= 0.125].sum() / total) if total > 1e-18 else 0.0


def nmae_pct(pred_k: np.ndarray, tgt_k: np.ndarray) -> float:
    denom = float(np.abs(tgt_k).sum())
    return float(100.0 * np.abs(pred_k - tgt_k).sum() / denom) if denom > 1e-30 else 0.0


def flame_iou(pred_k: np.ndarray, tgt_k: np.ndarray, thresh: float) -> float:
    pm = pred_k >= thresh
    tm = tgt_k >= thresh
    union = np.logical_or(pm, tm).sum()
    return float(np.logical_and(pm, tm).sum() / union) if union > 0 else 1.0


def load_split_tensor(data: TemperatureData, split: str, t_range: tuple[float, float]) -> torch.Tensor:
    ds = data.dataset(split, temperature_range=t_range)
    arr = torch.stack([ds[i] for i in range(len(ds))], dim=0)  # [N, 1, 192, 256]
    return arr


def train_one_scale(
    scale: int,
    train_x: torch.Tensor,
    val_x: torch.Tensor,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    base_channels: int,
    grad_weight: float,
    ckpt_path: Path,
) -> SpatialUNet:
    op = SpatialObservation("sr", sr_scale=scale)
    model = SpatialUNet("sr", base_channels=base_channels).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    train_loader = DataLoader(TensorDataset(train_x), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(val_x), batch_size=batch_size, shuffle=False)

    use_amp = device.type == "cuda"
    cc_major = torch.cuda.get_device_capability(device)[0] if use_amp else 0
    amp_dtype = torch.bfloat16 if (use_amp and cc_major >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    best_val = float("inf")
    best_state = None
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
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, 30, epochs) or ep % 10 == 0:
            print(
                f"[UNet SR {scale:2d}x] ep={ep:02d}/{epochs} train={tr_loss:.6f} val={va_loss:.6f} "
                f"best={best_val:.6f} ({perf_counter() - t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    torch.save(
        {
            "scale": scale,
            "base_channels": base_channels,
            "best_val_mse": best_val,
            "epochs": epochs,
            "state_dict": best_state,
        },
        ckpt_path,
    )
    return model


@torch.no_grad()
def eval_scale(
    model: SpatialUNet,
    scale: int,
    targets_k: np.ndarray,
    cases: list[str],
    t_range: tuple[float, float],
    device: torch.device,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    op = SpatialObservation("sr", sr_scale=scale)
    low, high = t_range
    span = high - low
    gt_norm = torch.from_numpy((targets_k - low) / span).float().unsqueeze(1).to(device)
    obs = op.measure(gt_norm)

    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    t0 = perf_counter()
    pred_norm = model(obs, op)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    spf = (perf_counter() - t0) / len(cases)

    proj_norm = op.project(pred_norm, obs)
    raw_k = pred_norm.squeeze(1).cpu().numpy() * span + low
    proj_k = proj_norm.squeeze(1).cpu().numpy() * span + low

    known = torch.ones((1, 1, 192, 256), dtype=torch.bool)

    def _score(arr_k: np.ndarray, tag: str) -> dict:
        per_frame = []
        for i, cname in enumerate(cases):
            p_n = torch.from_numpy((arr_k[i] - low) / span).float()[None, None]
            t_n = torch.from_numpy((targets_k[i] - low) / span).float()[None, None]
            m = _frame_metrics(p_n, t_n, op.measure(t_n), op.measure(p_n), known, task="sr", temperature_range=t_range)
            m["case"] = cname
            m["index"] = TEST9_INDICES[i]
            m["nmae_pct"] = nmae_pct(arr_k[i], targets_k[i])
            m["iou_1000k"] = flame_iou(arr_k[i], targets_k[i], 1000.0)
            m["iou_1200k"] = flame_iou(arr_k[i], targets_k[i], 1200.0)
            m["hf_ratio_pred"] = hf_energy_ratio(arr_k[i])
            m["hf_ratio_gt"] = hf_energy_ratio(targets_k[i])
            per_frame.append(m)
        keys = [
            "rmse_k", "mae_k", "nmae_pct", "gradient_mae_k_per_grid_cell", "ssim",
            "observation_rmse_k", "iou_1000k", "iou_1200k", "hf_ratio_pred", "hf_ratio_gt",
        ]
        return {
            "tag": tag,
            "seconds_per_frame": spf,
            "summary": {k: float(np.mean([r[k] for r in per_frame])) for k in keys},
            "per_frame": per_frame,
        }

    return _score(raw_k, f"unet_{scale}x_raw"), _score(proj_k, f"unet_{scale}x_proj"), raw_k, proj_k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scales", default="2,4,8,16")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--grad-weight", type=float, default=0.05)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = TemperatureData(args.data_root, fields=("T",))
    t_range = data.training_range()
    print(f"Device: {device} | Train range: {t_range}", flush=True)
    train_x = load_split_tensor(data, "train", t_range)
    val_x = load_split_tensor(data, "val", t_range)
    ds_test = data.dataset("test")
    targets_k = np.stack([ds_test[idx].squeeze(0).numpy() for idx in TEST9_INDICES], axis=0)
    cases = [data._files[ds_test._samples[idx][0]]["case"] for idx in TEST9_INDICES]

    scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]
    summary = {
        "device": str(device),
        "epochs": args.epochs,
        "base_channels": args.base_channels,
        "train_range": list(t_range),
        "cases": cases,
        "scales": {},
    }
    saved = {"targets_k": targets_k}

    for sc in scales:
        ckpt_path = out_dir / f"unet_sr_{sc}x.pt"
        model = train_one_scale(
            sc, train_x, val_x,
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, base_channels=args.base_channels, grad_weight=args.grad_weight,
            ckpt_path=ckpt_path,
        )
        r_raw, r_proj, raw_k, proj_k = eval_scale(model, sc, targets_k, cases, t_range, device)
        summary["scales"][f"{sc}x"] = {"raw": r_raw, "proj": r_proj}
        saved[f"unet_{sc}x_raw"] = raw_k
        saved[f"unet_{sc}x_proj"] = proj_k
        sr = r_raw["summary"]; sp = r_proj["summary"]
        print(
            f"==> [UNet {sc:2d}x test9] raw RMSE={sr['rmse_k']:.2f} K (NMAE={sr['nmae_pct']:.2f}%) | "
            f"proj RMSE={sp['rmse_k']:.2f} K (NMAE={sp['nmae_pct']:.2f}%) | "
            f"1200K_IoU={sr['iou_1200k']:.3f} | HF={sr['hf_ratio_pred']*100:.2f}% (GT {sr['hf_ratio_gt']*100:.2f}%) | "
            f"{r_raw['seconds_per_frame']*1000:.2f} ms/f",
            flush=True,
        )

    (out_dir / "unet_sr_2x_16x_test9.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out_dir / "unet_sr_2x_16x_test9_fields.npz", **saved)
    print(f"Saved {out_dir / 'unet_sr_2x_16x_test9.json'}", flush=True)


if __name__ == "__main__":
    main()
