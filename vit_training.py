#!/usr/bin/env python3
"""Stage 2: Train the canonical unconditional FlameDiff prior (Adap-DPS Native).

Loads a frozen Stage-1 AutoEncoder, pre-encodes training/validation latents into
RAM, fits exact per-channel N(0, 1) standardization strictly on training latents,
and trains an unconditional ViTDecoder (num_feats=0) or LatentUNet with EMA.

Usage:
    python vit_training.py --config config/default_training.yaml
    python vit_training.py --config config/default_training.yaml \
        --set diffusion.prior_arch=unet --set diffusion.epochs=60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import FlameDiffDataset
from training.EnDecoderAgent import AutoEncoderAgent
from training.FlameAgent import FlameAgent
from training.config_utils import cuda_amp_config, load_config, resolve_device, seed_everything


@torch.no_grad()
def encode_dataset_to_ram(
    ae_model: torch.nn.Module,
    dataset: FlameDiffDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    ae_model.eval()
    loader = DataLoader(dataset, batch_size=max(32, batch_size), shuffle=False, num_workers=0)
    chunks = []
    for batch in loader:
        z = ae_model.encoder(batch.to(device, non_blocking=True))
        chunks.append(z.detach().cpu().float())
    return torch.cat(chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train canonical unconditional FlameDiff diffusion prior (Stage 2).")
    parser.add_argument("--config", default="config/default_training.yaml", help="Path to YAML config.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume denoiser/EMA/epoch from.")
    parser.add_argument("--set", action="append", default=[], dest="overrides", help="Override config key=value.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(int(cfg.get("seed", 0)))
    device = resolve_device(cfg.get("device", "auto"))

    data_cfg = cfg["data"]
    diff_cfg = cfg["diffusion"]
    out_root = Path(cfg["log_dir"])

    ae_ckpt_path = diff_cfg.get("endecoder_ckpt") or str(out_root / "autoencoder" / "best.pt")
    ae_agent, ae_ckpt = AutoEncoderAgent.from_checkpoint(ae_ckpt_path, device=device)
    fields = tuple(ae_ckpt.get("fields", data_cfg.get("fields", ["T"])))
    field_ranges = ae_ckpt["field_ranges"]
    channel_stats = ae_ckpt.get("channel_stats", {})
    split_cfg = ae_ckpt.get("split_config", {})
    train_frames = tuple(split_cfg.get("train_frames", data_cfg.get("train_frames", [0, 130])))
    val_frames = tuple(split_cfg.get("val_frames", data_cfg.get("val_frames", [140, 160])))
    holdout_cases = tuple(split_cfg.get("holdout_cases", data_cfg.get("holdout_cases", [])))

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

    prior_config = {
        "prior_arch": str(diff_cfg.get("prior_arch", "vit")),
        "d_model": int(diff_cfg.get("d_model", 256)),
        "num_heads": int(diff_cfg.get("num_heads", 8)),
        "num_layers": int(diff_cfg.get("num_layers", 8)),
        "unet_base_channels": int(diff_cfg.get("unet_base_channels", 64)),
    }
    scheduler_config = {
        "num_train_timesteps": int(diff_cfg.get("num_train_timesteps", 1000)),
        "beta_schedule": str(diff_cfg.get("beta_schedule", "squaredcos_cap_v2")),
        "timestep_spacing": str(diff_cfg.get("timestep_spacing", "trailing")),
        "clip_sample": bool(diff_cfg.get("clip_sample", True)),
        "clip_sample_range": float(diff_cfg.get("clip_sample_range", 4.0)),
    }

    agent = FlameAgent(
        ae_config=ae_ckpt["ae_config"],
        ae_weights=ae_ckpt["weights"],
        prior_config=prior_config,
        scheduler_config=scheduler_config,
        fields=fields,
        field_ranges=field_ranges,
        channel_stats=channel_stats,
        ema_decay=float(diff_cfg.get("ema_decay", 0.999)),
    ).to(device)

    batch_size = int(diff_cfg.get("batch_size", 16))
    t_enc = perf_counter()
    raw_train_z = encode_dataset_to_ram(agent.autoendecoder, train_ds, batch_size=batch_size, device=device)
    raw_val_z = encode_dataset_to_ram(agent.autoendecoder, val_ds, batch_size=batch_size, device=device)
    lat_mean, lat_std = agent.fit_latent_scale(raw_train_z, min_std_check=1e-2)
    print(
        f"[Prior] Encoded latents in {perf_counter() - t_enc:.1f}s | "
        f"train={tuple(raw_train_z.shape)} val={tuple(raw_val_z.shape)} | "
        f"latent_mean={[round(x, 4) for x in lat_mean]} latent_std={[round(x, 4) for x in lat_std]}",
        flush=True,
    )

    mean_cpu = torch.tensor(lat_mean, dtype=torch.float32).view(1, -1, 1, 1)
    std_cpu = torch.tensor(lat_std, dtype=torch.float32).view(1, -1, 1, 1)
    std_train_z = (raw_train_z - mean_cpu) / std_cpu
    std_val_z = (raw_val_z - mean_cpu) / std_cpu

    train_loader = DataLoader(TensorDataset(std_train_z), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(std_val_z), batch_size=batch_size, shuffle=False)

    epochs = int(diff_cfg.get("epochs", 80))
    max_steps = diff_cfg.get("max_steps")
    max_steps = int(max_steps) if max_steps is not None else None
    total_steps = min(epochs * len(train_loader), max_steps) if max_steps is not None else epochs * len(train_loader)
    lr = float(diff_cfg.get("lr", 2e-4))
    grad_clip = float(diff_cfg.get("grad_clip", 1.0))
    save_every = int(diff_cfg.get("save_every", 20))

    opt = torch.optim.AdamW(agent.denoiser.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.01)
    use_amp, amp_dtype, scaler = cuda_amp_config(device)

    out_dir = out_root / f"prior_{prior_config['prior_arch']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    split_config = {
        "train_frames": list(train_frames),
        "val_frames": list(val_frames),
        "test_frames": list(data_cfg.get("test_frames", [170, 200])),
        "holdout_cases": list(holdout_cases),
    }

    n_params = sum(p.numel() for p in agent.denoiser.parameters())
    print(
        f"[Prior] device={device} arch={prior_config['prior_arch']} fields={fields} "
        f"lat_ch={agent.latent_channels} params={n_params/1e6:.2f}M "
        f"epochs={epochs} total_steps={total_steps} schedule={scheduler_config['beta_schedule']}",
        flush=True,
    )

    best_val = float("inf")
    start_epoch = 1
    global_step = 0
    history = []
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if r_ckpt.get("ae_config") != agent.ae_config:
            raise ValueError(
                f"Resume checkpoint ae_config mismatch: checkpoint={r_ckpt.get('ae_config')} "
                f"vs current={agent.ae_config}"
            )
        if list(r_ckpt.get("fields", [])) != list(fields):
            raise ValueError(
                f"Resume checkpoint fields mismatch: checkpoint={r_ckpt.get('fields')} vs current={list(fields)}"
            )
        if r_ckpt.get("prior_config", {}).get("prior_arch") != prior_config["prior_arch"]:
            raise ValueError(
                f"Resume checkpoint prior_arch mismatch: checkpoint={r_ckpt.get('prior_config', {}).get('prior_arch')} "
                f"vs current={prior_config['prior_arch']}"
            )
        agent.ema_denoiser.load_state_dict(r_ckpt["weights"], strict=True)
        agent.denoiser.load_state_dict(r_ckpt.get("raw_weights", r_ckpt["weights"]), strict=True)
        if "optimizer_state" in r_ckpt:
            opt.load_state_dict(r_ckpt["optimizer_state"])
        start_epoch = int(r_ckpt.get("epoch", 0)) + 1
        global_step = int(r_ckpt.get("global_step", (start_epoch - 1) * len(train_loader)))
        for pg in opt.param_groups:
            pg["lr"] = lr
            pg["initial_lr"] = lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.01)
        best_pt = out_dir / "best.pt"
        if best_pt.is_file():
            best_val = float(torch.load(best_pt, map_location="cpu", weights_only=False).get("val_loss", float("inf")))
        else:
            best_val = float(r_ckpt.get("val_loss", float("inf")))
        for _ in range(global_step):
            sched.step()
        print(
            f"[Prior] Resumed from {args.resume} at epoch={start_epoch - 1} step={global_step} "
            f"(existing best_val={best_val:.6f}, lr={sched.get_last_lr()[0]:.3e}, "
            f"opt_restored={'optimizer_state' in r_ckpt})",
            flush=True,
        )
    t0 = perf_counter()

    ep = start_epoch - 1
    va_loss = best_val
    for ep in range(start_epoch, epochs + 1):
        agent.denoiser.train()
        tr_loss = 0.0
        n_seen = 0
        for (z_batch,) in train_loader:
            if max_steps is not None and global_step >= max_steps:
                break
            z_batch = z_batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss = agent.training_loss_from_latent(z_batch, use_ema=False)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(agent.denoiser.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.denoiser.parameters(), grad_clip)
                opt.step()
            sched.step()
            agent.update_ema()
            tr_loss += float(loss.item()) * z_batch.shape[0]
            n_seen += z_batch.shape[0]
            global_step += 1
        tr_loss /= max(n_seen, 1)

        # Deterministic validation with EMA weights (fixed seed per epoch for clean curves)
        agent.ema_denoiser.eval()
        va_loss = 0.0
        va_n = 0
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(int(cfg.get("seed", 0)) + 12345)
        with torch.no_grad():
            for (z_batch,) in val_loader:
                z_batch = z_batch.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    loss = agent.training_loss_from_latent(z_batch, use_ema=True)
                va_loss += float(loss.item()) * z_batch.shape[0]
                va_n += z_batch.shape[0]
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        va_loss /= max(va_n, 1)

        history.append({
            "epoch": ep,
            "global_step": global_step,
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "lr": float(sched.get_last_lr()[0]),
            "elapsed_s": perf_counter() - t0,
        })

        if va_loss < best_val:
            best_val = va_loss
            agent.save_checkpoint(
                out_dir / "best.pt",
                epoch=ep,
                global_step=global_step,
                val_loss=va_loss,
                split_config=split_config,
                optimizer_state=opt.state_dict(),
            )
        if save_every > 0 and ep % save_every == 0:
            agent.save_checkpoint(
                out_dir / f"epoch_{ep:04d}.pt",
                epoch=ep,
                global_step=global_step,
                val_loss=va_loss,
                split_config=split_config,
                optimizer_state=opt.state_dict(),
            )

        if ep == 1 or ep == epochs or ep % max(1, min(10, save_every)) == 0 or (max_steps is not None and global_step >= max_steps):
            print(
                f"[Prior] ep={ep:03d}/{epochs} step={global_step} train={tr_loss:.6f} "
                f"val_ema={va_loss:.6f} best={best_val:.6f} ({perf_counter() - t0:.1f}s)",
                flush=True,
            )

        if max_steps is not None and global_step >= max_steps:
            break

    agent.save_checkpoint(
        out_dir / "last.pt",
        epoch=ep,
        global_step=global_step,
        val_loss=va_loss,
        split_config=split_config,
        optimizer_state=opt.state_dict(),
    )
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[Prior] Done. Best checkpoint saved to {out_dir / 'best.pt'} (val_loss={best_val:.6f})", flush=True)


if __name__ == "__main__":
    main()
