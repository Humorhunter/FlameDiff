"""Pure-PyTorch AutoEncoderAgent built on original FlameDiff's AutoEnDecoder / MSCAE."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.EnDeCoder import build_autoencoder


def gradient_l1_loss(pred: torch.Tensor, target: torch.Tensor, channel_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    dx = (torch.diff(pred, dim=-1) - torch.diff(target, dim=-1)).abs()
    dy = (torch.diff(pred, dim=-2) - torch.diff(target, dim=-2)).abs()
    if channel_weights is not None:
        w = channel_weights.view(1, -1, 1, 1)
        return 0.5 * ((dx * w).mean() + (dy * w).mean())
    return 0.5 * (dx.mean() + dy.mean())


def latent_tv_loss(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.diff(z, dim=-1).abs().mean() + torch.diff(z, dim=-2).abs().mean())


class AutoEncoderAgent(nn.Module):
    """Pure-PyTorch wrapper around FlameDiff's AutoEnDecoder (legacy or mscae)."""

    def __init__(
        self,
        *,
        ae_config: Optional[Dict[str, Any]] = None,
        fields: Sequence[str] = ("T",),
        field_ranges: Optional[Dict[str, Sequence[float]]] = None,
        channel_stats: Optional[Dict[str, Dict[str, float]]] = None,
        grad_loss_weight: float = 0.05,
        latent_reg_weight: float = 1e-4,
        latent_tv_weight: float = 0.0,
    ):
        super().__init__()
        self.fields = tuple(fields)
        cfg = {
            "arch": "legacy",
            "in_channels": len(self.fields),
            "latent_channels": max(1, len(self.fields)),
            "latent_activation": "linear",
            "output_activation": "linear",
        }
        if ae_config:
            cfg.update(ae_config)
        cfg["in_channels"] = len(self.fields)
        self.ae_config = cfg
        self.field_ranges = {fn: [float(field_ranges[fn][0]), float(field_ranges[fn][1])] for fn in self.fields} if field_ranges else {}
        self.channel_stats = dict(channel_stats) if channel_stats else {}
        self.grad_loss_weight = float(grad_loss_weight)
        self.latent_reg_weight = float(latent_reg_weight)
        self.latent_tv_weight = float(latent_tv_weight)

        self.model = build_autoencoder(self.ae_config)

        # Channel-balanced weights (unit mean) when training multi-field AE
        if self.channel_stats and len(self.fields) > 1:
            inv_var = [1.0 / max(float(self.channel_stats[fn]["norm_std"]) ** 2, 1e-6) for fn in self.fields]
            mean_w = sum(inv_var) / len(inv_var)
            weights = [v / mean_w for v in inv_var]
        else:
            weights = [1.0] * len(self.fields)
        self.register_buffer("channel_weights", torch.tensor(weights, dtype=torch.float32))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.model.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def compute_loss(self, batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        levels = self.model.encode_levels(batch) if hasattr(self.model, "encode_levels") else None
        if levels is not None:
            pred = self.model.decoder.forward_levels(*levels)
        else:
            z = self.model.encoder(batch)
            pred = self.model.decoder(z)
        w = self.channel_weights.to(device=batch.device, dtype=batch.dtype).view(1, -1, 1, 1)
        mse = ((pred - batch).square() * w).mean()
        total = mse
        if self.grad_loss_weight > 0.0:
            total = total + self.grad_loss_weight * gradient_l1_loss(pred, batch, self.channel_weights.to(batch.device, batch.dtype))
        if self.latent_reg_weight > 0.0:
            if levels is not None:
                reg = sum(lv.square().mean() for lv in levels) / len(levels)
            else:
                reg = z.square().mean()
            total = total + self.latent_reg_weight * reg
        if self.latent_tv_weight > 0.0:
            if levels is not None:
                tv = sum(latent_tv_loss(lv) for lv in levels) / len(levels)
            else:
                tv = latent_tv_loss(z)
            total = total + self.latent_tv_weight * tv
        return {"loss": total, "mse": mse.detach()}

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        epoch: int,
        val_loss: float,
        split_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": "autoencoder",
            "fields": list(self.fields),
            "field_ranges": self.field_ranges,
            "channel_stats": self.channel_stats,
            "ae_config": dict(self.ae_config),
            "joint_latent_channels": int(getattr(self.model, "latent_channels", self.ae_config.get("latent_channels", 1))),
            "split_config": split_config or {},
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "weights": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> tuple["AutoEncoderAgent", dict]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(
            ae_config=ckpt["ae_config"],
            fields=ckpt.get("fields", ("T",)),
            field_ranges=ckpt.get("field_ranges", {}),
            channel_stats=ckpt.get("channel_stats", {}),
        )
        agent.model.load_state_dict(ckpt["weights"], strict=True)
        agent.to(device)
        return agent, ckpt
