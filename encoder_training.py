#!/usr/bin/env python3
"""Stage 1: Train the leak-free FlameDiff AutoEncoder (legacy linear or MSCAE).

Usage:
    python encoder_training.py --config config/default_training.yaml
    python encoder_training.py --config config/default_training.yaml \
        --set data.fields=T,OH,HO2 --set autoencoder.latent_channels=3 --set autoencoder.arch=mscae
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from dataset import FlameDiffDataset, compute_train_stats
from training.EnDecoderAgent import AutoEncoderAgent
from training.config_utils import cuda_amp_config, load_config, resolve_device, seed_everything


def _load_ae_init_state(agent: AutoEncoderAgent, path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "weights" in payload:
        state = payload["weights"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
    else:
        state = payload
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Expected a non-empty AE state_dict in {path}")

    normalized = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        for prefix in ("_model.", "autoendecoder.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        normalized[key] = value

    target = agent.model.state_dict()
    filtered = {k: v for k, v in normalized.items() if k in target}
    missing = sorted(set(target) - set(filtered))
    if missing:
        raise RuntimeError(f"AE init checkpoint {path} is missing {len(missing)} tensors, e.g. {missing[:3]}")
    agent.model.load_state_dict(filtered, strict=True)
    return len(filtered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train canonical FlameDiff AutoEncoder (Stage 1).")
    parser.add_argument("--config", default="config/default_training.yaml", help="Path to YAML config.")
    parser.add_argument("--set", action="append", default=[], dest="overrides", help="Override config key=value.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(int(cfg.get("seed", 0)))
    device = resolve_device(cfg.get("device", "auto"))

    data_cfg = cfg["data"]
    ae_cfg = cfg["autoencoder"]
    fields = tuple(data_cfg.get("fields", ["T"]))
    train_frames = tuple(data_cfg.get("train_frames", [0, 130]))
    val_frames = tuple(data_cfg.get("val_frames", [140, 160]))
    holdout_cases = tuple(data_cfg.get("holdout_cases", []))

    field_ranges, channel_stats = compute_train_stats(
        cfg["cache_path"],
        fields=fields,
        train_frames=train_frames,
        holdout_cases=holdout_cases,
    )

    train_ds = FlameDiffDataset(
        cfg["cache_path"],
        fields=fields,
        split="train",
        frame_range=train_frames,
        field_ranges=field_ranges,
        holdout_cases=holdout_cases,
        normalize=True,
    )
    val_ds = FlameDiffDataset(
        cfg["cache_path"],
        fields=fields,
        split="val",
        frame_range=val_frames,
        field_ranges=field_ranges,
        holdout_cases=holdout_cases,
        normalize=True,
    )

    num_workers = int(data_cfg.get("num_workers", 4)) if device.type == "cuda" else 0
    batch_size = int(ae_cfg.get("batch_size", 16))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    model_ae_cfg = {
        "arch": str(ae_cfg.get("arch", "legacy")),
        "in_channels": len(fields),
        "latent_channels": int(ae_cfg.get("latent_channels", len(fields))),
        "latent_activation": str(ae_cfg.get("latent_activation", "linear")),
        "output_activation": str(ae_cfg.get("output_activation", "linear")),
    }
    if model_ae_cfg["arch"] in ("mscae", "mslatent3"):
        model_ae_cfg["base_channels"] = int(ae_cfg.get("base_channels", 48))
    agent = AutoEncoderAgent(
        ae_config=model_ae_cfg,
        fields=fields,
        field_ranges=field_ranges,
        channel_stats=channel_stats,
        grad_loss_weight=float(ae_cfg.get("grad_loss_weight", 0.05)),
        latent_reg_weight=float(ae_cfg.get("latent_reg_weight", 1e-4)),
        latent_tv_weight=float(ae_cfg.get("latent_tv_weight", 0.0)),
    ).to(device)

    init_ckpt = ae_cfg.get("init_ckpt")
    if init_ckpt:
        init_path = Path(str(init_ckpt)).expanduser()
        if not init_path.is_absolute():
            init_path = Path.cwd() / init_path
        if not init_path.is_file():
            raise FileNotFoundError(f"autoencoder.init_ckpt not found: {init_path}")
        loaded = _load_ae_init_state(agent, init_path)
        print(f"[AE] init_ckpt={init_path} loaded={loaded} tensors", flush=True)

    epochs = int(ae_cfg.get("epochs", 80))
    lr = float(ae_cfg.get("lr", 3e-4))
    save_every = int(ae_cfg.get("save_every", 20))
    opt = torch.optim.Adam(agent.model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.01)
    use_amp, amp_dtype, scaler = cuda_amp_config(device)

    out_dir = Path(cfg["log_dir"]) / "autoencoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    split_config = {
        "train_frames": list(train_frames),
        "val_frames": list(val_frames),
        "test_frames": list(data_cfg.get("test_frames", [170, 200])),
        "holdout_cases": list(holdout_cases),
    }

    n_params = sum(p.numel() for p in agent.model.parameters())
    joint_lat = int(getattr(agent.model, "latent_channels", model_ae_cfg["latent_channels"]))
    print(
        f"[AE] device={device} arch={model_ae_cfg['arch']} fields={fields} "
        f"lat_ch={model_ae_cfg['latent_channels']} joint_lat_ch={joint_lat} params={n_params/1e6:.2f}M "
        f"train={len(train_ds)} val={len(val_ds)} epochs={epochs}",
        flush=True,
    )

    if model_ae_cfg["output_activation"] == "relu":
        with torch.no_grad():
            probe = next(iter(train_loader)).to(device, non_blocking=True)
            probe_out = agent.model(probe)
        if float(probe_out.abs().max().item()) == 0.0:
            raise RuntimeError(
                "Dead ReLU at initialization: the decoder output is all zero, so gradients are zero. "
                "Use --set autoencoder.output_activation=linear, or initialize from a trained AE via "
                "--set autoencoder.init_ckpt=weights/EnDecoder_new.ckpt."
            )

    best_val = float("inf")
    history = []
    t0 = perf_counter()

    for ep in range(1, epochs + 1):
        agent.train()
        tr_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                losses = agent.compute_loss(batch)
                loss = losses["loss"]
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
                opt.step()
            tr_loss += float(loss.item()) * batch.shape[0]
        sched.step()
        tr_loss /= len(train_ds)

        agent.eval()
        va_loss = 0.0
        va_sq = torch.zeros(len(fields), dtype=torch.float64)
        va_abs = torch.zeros(len(fields), dtype=torch.float64)
        va_gt_abs = torch.zeros(len(fields), dtype=torch.float64)
        va_px = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    losses = agent.compute_loss(batch)
                    pred = agent.forward(batch)
                va_loss += float(losses["mse"].item()) * batch.shape[0]
                pred_f = pred.float().cpu()
                tgt_f = batch.float().cpu()
                for c, fn in enumerate(fields):
                    lo, hi = field_ranges[fn]
                    span = hi - lo
                    p_phys = pred_f[:, c] * span + lo
                    t_phys = tgt_f[:, c] * span + lo
                    diff = p_phys - t_phys
                    va_sq[c] += float(diff.square().sum().item())
                    va_abs[c] += float(diff.abs().sum().item())
                    va_gt_abs[c] += float(t_phys.abs().sum().item())
                va_px += int(batch.shape[0] * batch.shape[-2] * batch.shape[-1])
        va_loss /= len(val_ds)

        per_field_metrics = {}
        parts = []
        for c, fn in enumerate(fields):
            rmse = float((va_sq[c] / va_px).sqrt().item())
            nmae = float(100.0 * va_abs[c].item() / max(va_gt_abs[c].item(), 1e-30))
            per_field_metrics[fn] = {"rmse": rmse, "nmae_pct": nmae}
            parts.append(f"{fn}_rmse={rmse:.3g}({nmae:.2f}%)")

        row = {
            "epoch": ep,
            "train_loss": tr_loss,
            "val_mse": va_loss,
            "val_fields": per_field_metrics,
            "lr": float(sched.get_last_lr()[0]),
            "elapsed_s": perf_counter() - t0,
        }
        history.append(row)

        if va_loss < best_val:
            best_val = va_loss
            agent.save_checkpoint(out_dir / "best.pt", epoch=ep, val_loss=va_loss, split_config=split_config)
        if save_every > 0 and ep % save_every == 0:
            agent.save_checkpoint(out_dir / f"epoch_{ep:04d}.pt", epoch=ep, val_loss=va_loss, split_config=split_config)

        if ep == 1 or ep == epochs or ep % max(1, min(10, save_every)) == 0:
            print(
                f"[AE] ep={ep:03d}/{epochs} train={tr_loss:.6f} val_mse={va_loss:.6f} "
                f"best={best_val:.6f} | {' '.join(parts)} ({perf_counter() - t0:.1f}s)",
                flush=True,
            )

    agent.save_checkpoint(out_dir / "last.pt", epoch=epochs, val_loss=va_loss, split_config=split_config)
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[AE] Done. Best checkpoint saved to {out_dir / 'best.pt'} (val_mse={best_val:.6f})", flush=True)


if __name__ == "__main__":
    main()
