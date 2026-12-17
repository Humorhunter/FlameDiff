"""Canonical Unconditional FlameAgent (Pure PyTorch, Adap-DPS Native).

Built directly on original FlameDiff's AutoEnDecoder + ViTDecoder (with optional
MSCAE / LatentUNet via config), upgraded with:
  1. Unconditional diffusion prior (num_feats=0, zero fixed-sensor hardcoding)
  2. Exact per-channel latent N(0, 1) standardization saved inside checkpoints
  3. Cosine DDPM noise schedule (squaredcos_cap_v2, trailing, clip_sample_range=4.0)
  4. Exponential Moving Average (EMA) weights for clean sampling
  5. Native Wu et al. (2025) Adaptive Normalized DPS posterior sampling (sample_adap_dps)
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler

from model.EnDeCoder import build_autoencoder
from model.LatentUNet import LatentUNet
from model.ViTDecoder import ViTDecoder


def build_prior(prior_config: Dict[str, Any]) -> nn.Module:
    arch = str(prior_config.get("prior_arch", "vit")).lower()
    in_channels = int(prior_config.get("in_channels", 1))
    if arch == "vit":
        return ViTDecoder(
            d_model=int(prior_config.get("d_model", 256)),
            img_size=tuple(prior_config.get("img_size", (48, 64))),
            num_heads=int(prior_config.get("num_heads", 8)),
            num_layers=int(prior_config.get("num_layers", 8)),
            num_feats=0,
            in_channels=in_channels,
        )
    if arch == "unet":
        return LatentUNet(
            in_channels=in_channels,
            base_channels=int(prior_config.get("unet_base_channels", 64)),
        )
    raise ValueError(f"Unsupported prior_arch={arch!r}; expected 'vit' or 'unet'")


def build_scheduler(scheduler_config: Dict[str, Any]) -> DDPMScheduler:
    return DDPMScheduler(
        num_train_timesteps=int(scheduler_config.get("num_train_timesteps", 1000)),
        beta_schedule=str(scheduler_config.get("beta_schedule", "squaredcos_cap_v2")),
        timestep_spacing=str(scheduler_config.get("timestep_spacing", "trailing")),
        clip_sample=bool(scheduler_config.get("clip_sample", True)),
        clip_sample_range=float(scheduler_config.get("clip_sample_range", 4.0)),
    )


class FlameAgent(nn.Module):
    """Unconditional Latent Diffusion Agent natively aligned with Adap-DPS."""

    def __init__(
        self,
        *,
        ae_config: Dict[str, Any],
        ae_weights: Optional[Dict[str, torch.Tensor]] = None,
        prior_config: Optional[Dict[str, Any]] = None,
        scheduler_config: Optional[Dict[str, Any]] = None,
        fields: Sequence[str] = ("T",),
        field_ranges: Optional[Dict[str, Sequence[float]]] = None,
        channel_stats: Optional[Dict[str, Dict[str, float]]] = None,
        ema_decay: float = 0.999,
    ):
        super().__init__()
        self.fields = tuple(fields)
        self.ae_config = dict(ae_config)
        self.field_ranges = {fn: [float(field_ranges[fn][0]), float(field_ranges[fn][1])] for fn in self.fields} if field_ranges else {}
        self.channel_stats = dict(channel_stats) if channel_stats else {}
        self.ema_decay = float(ema_decay)

        # Frozen autoencoder
        self.autoendecoder = build_autoencoder(self.ae_config)
        if ae_weights is not None:
            self.autoendecoder.load_state_dict(ae_weights, strict=True)
        # For legacy/mscae this equals ae_config["latent_channels"]; for
        # mslatent3 it is 3 * the per-level channel count.
        self.latent_channels = int(
            getattr(self.autoendecoder, "latent_channels", self.ae_config.get("latent_channels", len(self.fields)))
        )
        self.autoendecoder.eval()
        self.autoendecoder.requires_grad_(False)

        # Unconditional denoiser (ViTDecoder with num_feats=0, or LatentUNet)
        p_cfg = {
            "prior_arch": "vit",
            "in_channels": self.latent_channels,
            "d_model": 256,
            "num_heads": 8,
            "num_layers": 8,
            "unet_base_channels": 64,
            "img_size": [48, 64],
        }
        if prior_config:
            p_cfg.update(prior_config)
        p_cfg["in_channels"] = self.latent_channels
        self.prior_config = p_cfg
        self.denoiser = build_prior(self.prior_config)
        self.ema_denoiser = copy.deepcopy(self.denoiser)
        self.ema_denoiser.eval()
        self.ema_denoiser.requires_grad_(False)

        # Noise scheduler (cosine by default for smooth Adap-DPS gradients)
        s_cfg = {
            "num_train_timesteps": 1000,
            "beta_schedule": "squaredcos_cap_v2",
            "timestep_spacing": "trailing",
            "clip_sample": True,
            "clip_sample_range": 4.0,
        }
        if scheduler_config:
            s_cfg.update(scheduler_config)
        self.scheduler_config = s_cfg
        self.scheduler = build_scheduler(self.scheduler_config)

        # Per-channel latent standardization buffers: z_std = (z_raw - mean) / std ~ N(0, 1)
        self.register_buffer("latent_mean", torch.zeros(1, self.latent_channels, 1, 1))
        self.register_buffer("latent_std", torch.ones(1, self.latent_channels, 1, 1))

    @torch.no_grad()
    def fit_latent_scale(
        self,
        raw_latents: torch.Tensor,
        *,
        min_std_check: float = 0.0,
    ) -> tuple[list[float], list[float]]:
        """Fit per-channel (mean, std) strictly on training latents [N, C_lat, H_lat, W_lat].

        If ``min_std_check > 0``, raises RuntimeError when any latent channel has
        raw std below ``min_std_check`` (preventing collapsed channels from being
        amplified into noise during standardization).
        """
        z64 = raw_latents.to(dtype=torch.float64)
        mean = z64.mean(dim=(0, 2, 3), keepdim=True).to(dtype=torch.float32)
        raw_std = z64.var(dim=(0, 2, 3), unbiased=False, keepdim=True).sqrt()
        raw_std_list = [float(x) for x in raw_std.flatten().tolist()]
        if min_std_check > 0.0 and min(raw_std_list) < float(min_std_check):
            raise RuntimeError(
                f"Refusing to train prior: collapsed AE latent channel detected "
                f"(std={raw_std_list}, threshold={min_std_check})"
            )
        std = raw_std.clamp_min(1e-5).to(dtype=torch.float32)
        self.latent_mean.copy_(mean.to(self.latent_mean.device))
        self.latent_std.copy_(std.to(self.latent_std.device))
        return mean.flatten().tolist(), std.flatten().tolist()

    def standardize_latent(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - self.latent_mean) / self.latent_std

    def unstandardize_latent(self, z_std: torch.Tensor) -> torch.Tensor:
        return z_std * self.latent_std + self.latent_mean

    @torch.no_grad()
    def encode_standardized(self, batch_norm: torch.Tensor) -> torch.Tensor:
        self.autoendecoder.eval()
        return self.standardize_latent(self.autoendecoder.encoder(batch_norm))

    def decode_standardized(self, z_std: torch.Tensor) -> torch.Tensor:
        return self.autoendecoder.decoder(self.unstandardize_latent(z_std))

    @torch.no_grad()
    def update_ema(self) -> None:
        d = self.ema_decay
        for ema_p, p in zip(self.ema_denoiser.parameters(), self.denoiser.parameters()):
            ema_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
        for ema_b, b in zip(self.ema_denoiser.buffers(), self.denoiser.buffers()):
            ema_b.data.copy_(b.data)

    def training_loss_from_latent(self, z_std: torch.Tensor, *, use_ema: bool = False) -> torch.Tensor:
        """Standard epsilon-prediction MSE loss on standardized latent tensors [B, C_lat, 48, 64]."""
        B = z_std.shape[0]
        device = z_std.device
        noise = torch.randn_like(z_std)
        t_max = int(self.scheduler_config["num_train_timesteps"])
        timesteps = torch.randint(0, t_max, (B,), device=device, dtype=torch.long)
        noisy = self.scheduler.add_noise(z_std, noise, timesteps)
        net = self.ema_denoiser if use_ema else self.denoiser
        pred_noise = net(noisy, None, timesteps.unsqueeze(1))
        return F.mse_loss(pred_noise, noise)

    def training_loss(self, batch_norm: torch.Tensor, *, use_ema: bool = False) -> torch.Tensor:
        with torch.no_grad():
            z_std = self.encode_standardized(batch_norm)
        return self.training_loss_from_latent(z_std, use_ema=use_ema)

    def default_channel_weights(self, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Unit-mean inverse-variance channel weights 1 / norm_std^2 for balanced multi-field Adap-DPS."""
        if len(self.fields) <= 1 or not self.channel_stats:
            return None
        inv_var = [1.0 / max(float(self.channel_stats[fn]["norm_std"]) ** 2, 1e-6) for fn in self.fields]
        mean_w = sum(inv_var) / len(inv_var)
        return torch.tensor([v / mean_w for v in inv_var], device=device, dtype=dtype)

    @torch.no_grad()
    def sample_unconditional(
        self,
        batch_size: int = 4,
        *,
        steps: int = 100,
        seed: int = 0,
        use_ema: bool = True,
    ) -> torch.Tensor:
        """Draw unconditional normalized fields [B, C, 192, 256] from the learned prior."""
        device = self.latent_mean.device
        net = (self.ema_denoiser if use_ema else self.denoiser).eval()
        self.autoendecoder.eval()

        sched = build_scheduler(self.scheduler_config)
        sched.set_timesteps(int(steps))
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn((batch_size, self.latent_channels, 48, 64), generator=g, dtype=torch.float32).to(device)

        for t in sched.timesteps.tolist():
            tb = torch.full((batch_size, 1), int(t), device=device, dtype=torch.long)
            eps = net(z, None, tb)
            z = sched.step(eps, int(t), z, generator=g).prev_sample
        return self.decode_standardized(z)

    def sample_adap_dps(
        self,
        observation: torch.Tensor,
        measure_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        project_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        steps: int = 100,
        dps_weight: float = 0.30,
        guidance_max_timestep: int = 950,
        channel_balance: bool = True,
        channel_weights: Optional[torch.Tensor] = None,
        seed: int = 0,
        use_ema: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior sampling via Adaptive Normalized DPS (Wu, Liang & Luo, Combust. Flame 282, 2025).

        Works identically on CUDA, Apple Silicon MPS, and CPU for batched observations
        of any matched-channel linear measurement operator (2x-16x SR, sensors, inpaint).

        Returns:
            (raw_field_norm, projected_field_norm) each of shape [B, C, 192, 256].
        """
        device = observation.device
        dtype = observation.dtype
        B = observation.shape[0]
        net = (self.ema_denoiser if use_ema else self.denoiser).eval()
        self.autoendecoder.eval()

        sched = build_scheduler(self.scheduler_config)
        sched.set_timesteps(int(steps))
        alphas_cumprod = sched.alphas_cumprod.to(device=device, dtype=dtype)
        clip_enabled = bool(self.scheduler_config.get("clip_sample", True))
        clip_bound = float(self.scheduler_config.get("clip_sample_range", 4.0))

        ch_w = channel_weights
        if ch_w is None and channel_balance:
            ch_w = self.default_channel_weights(device, dtype)

        g = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.randn((B, self.latent_channels, 48, 64), generator=g, dtype=dtype).to(device)

        prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            for t in sched.timesteps.tolist():
                tb = torch.full((B, 1), int(t), device=device, dtype=torch.long)
                if int(t) <= int(guidance_max_timestep):
                    ab = alphas_cumprod[int(t)]
                    with torch.enable_grad():
                        zc = z.detach().requires_grad_(True)
                        eps = net(zc, None, tb)
                        z0_hat = (zc - (1.0 - ab).sqrt() * eps) / ab.sqrt()
                        if clip_enabled:
                            z0_hat = z0_hat.clamp(-clip_bound, clip_bound)
                        x0_hat = self.decode_standardized(z0_hat)
                        res = observation - measure_fn(x0_hat)
                        if ch_w is not None and res.ndim >= 3 and res.shape[1] == ch_w.numel():
                            w_view = ch_w.view((1, -1) + (1,) * (res.ndim - 2))
                            loss = 0.5 * (res.square() * w_view).sum()
                        else:
                            loss = 0.5 * res.square().sum()
                        (grad,) = torch.autograd.grad(loss, zc)
                    with torch.no_grad():
                        eps_d = eps.detach()
                        grad_d = grad.detach()
                        eps_n = eps_d.flatten(1).norm(dim=1).view(B, 1, 1, 1)
                        grad_n = grad_d.flatten(1).norm(dim=1).view(B, 1, 1, 1)
                        valid = torch.isfinite(grad_n) & (grad_n > 1e-12)
                        step_dir = torch.where(
                            valid,
                            (float(dps_weight) * eps_n / grad_n.clamp_min(1e-12)) * grad_d,
                            torch.zeros_like(eps_d),
                        )
                        eps_cond = eps_d + step_dir
                        z = sched.step(eps_cond, int(t), zc.detach(), generator=g).prev_sample
                else:
                    with torch.no_grad():
                        eps = net(z, None, tb)
                        z = sched.step(eps, int(t), z, generator=g).prev_sample
        finally:
            torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)

        with torch.no_grad():
            raw = self.decode_standardized(z)
            proj = project_fn(raw, observation) if project_fn is not None else raw
        return raw, proj

    def denormalize(self, field_norm: torch.Tensor) -> torch.Tensor:
        """Convert [B, C, H, W] normalized field back to physical units."""
        out = field_norm.clone()
        for c, fn in enumerate(self.fields):
            if fn in self.field_ranges:
                lo, hi = self.field_ranges[fn]
                out[:, c] = out[:, c] * (hi - lo) + lo
        return out

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        epoch: int,
        global_step: int,
        val_loss: float,
        split_config: Optional[Dict[str, Any]] = None,
        optimizer_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": "unconditional_prior",
            "fields": list(self.fields),
            "field_ranges": self.field_ranges,
            "channel_stats": self.channel_stats,
            "ae_config": dict(self.ae_config),
            "ae_weights": {k: v.detach().cpu() for k, v in self.autoendecoder.state_dict().items()},
            "prior_config": dict(self.prior_config),
            "scheduler_config": dict(self.scheduler_config),
            "latent_scale": {
                "mean": self.latent_mean.detach().cpu().flatten().tolist(),
                "std": self.latent_std.detach().cpu().flatten().tolist(),
            },
            "ema_decay": self.ema_decay,
            "split_config": split_config or {},
            "epoch": int(epoch),
            "global_step": int(global_step),
            "val_loss": float(val_loss),
            "weights": {k: v.detach().cpu() for k, v in self.ema_denoiser.state_dict().items()},
            "raw_weights": {k: v.detach().cpu() for k, v in self.denoiser.state_dict().items()},
        }
        if optimizer_state is not None:
            payload["optimizer_state"] = optimizer_state
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> tuple["FlameAgent", dict]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(
            ae_config=ckpt["ae_config"],
            ae_weights=ckpt["ae_weights"],
            prior_config=ckpt["prior_config"],
            scheduler_config=ckpt["scheduler_config"],
            fields=ckpt.get("fields", ("T",)),
            field_ranges=ckpt.get("field_ranges", {}),
            channel_stats=ckpt.get("channel_stats", {}),
            ema_decay=float(ckpt.get("ema_decay", 0.999)),
        )
        agent.ema_denoiser.load_state_dict(ckpt["weights"], strict=True)
        raw_sd = ckpt.get("raw_weights", ckpt["weights"])
        agent.denoiser.load_state_dict(raw_sd, strict=True)
        ls = ckpt["latent_scale"]
        agent.latent_mean.copy_(torch.tensor(ls["mean"], dtype=torch.float32).view(1, -1, 1, 1))
        agent.latent_std.copy_(torch.tensor(ls["std"], dtype=torch.float32).view(1, -1, 1, 1))
        agent.to(device)
        agent.eval()
        return agent, ckpt
