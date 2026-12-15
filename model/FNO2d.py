"""2D Fourier Neural Operator (FNO2d) baselines for FlameDiff.

Implements Li et al. (ICLR 2021) 2D Fourier Neural Operator using native
``torch.fft.rfft2`` / ``irfft2`` with real-valued float32 spectral weight
storage for full compatibility across CPU, Apple MPS, CUDA FP16, and CUDA BF16.

Supports resolution-independent spatial super-resolution (``task="sr"``),
sparse sensor reconstruction via Voronoi gridding (``task="sensors"``), and
inpainting (``task="inpaint"``), matching the ``SpatialUNet`` forward contract.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from spatial_baselines import voronoi_interpolate


def _disable_autocast(device: torch.device):
    if device.type in {"cuda", "cpu"}:
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


class SpectralConv2d(nn.Module):
    """2D Fourier layer: FFT -> linear transform on low modes -> inverse FFT."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)

        scale = 1.0 / (self.in_channels * self.out_channels)
        # Store complex weights as (..., 2) real float32 pairs for AMP/MPS/checkpoint safety.
        self.weight1 = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes1, self.modes2, 2)
        )
        self.weight2 = nn.Parameter(
            scale * torch.randn(self.in_channels, self.out_channels, self.modes1, self.modes2, 2)
        )

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", inp, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        orig_dtype = x.dtype
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, w // 2 + 1)

        with _disable_autocast(x.device):
            x_f = x.float()
            x_ft = torch.fft.rfft2(x_f, norm="ortho")
            out_ft = torch.zeros(
                (b, self.out_channels, h, w // 2 + 1),
                dtype=torch.cfloat,
                device=x.device,
            )
            if m1 > 0 and m2 > 0:
                w1 = torch.view_as_complex(self.weight1[:, :, :m1, :m2].float().contiguous())
                w2 = torch.view_as_complex(self.weight2[:, :, :m1, :m2].float().contiguous())
                out_ft[:, :, :m1, :m2] = self._compl_mul2d(x_ft[:, :, :m1, :m2], w1)
                out_ft[:, :, -m1:, :m2] = self._compl_mul2d(x_ft[:, :, -m1:, :m2], w2)
            out = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
        return out.to(dtype=orig_dtype)


class FNO2d(nn.Module):
    """Standard 2D Fourier Neural Operator with coordinate lifting and non-periodic padding."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        *,
        modes1: int = 24,
        modes2: int = 24,
        width: int = 64,
        n_layers: int = 4,
        padding: int = 8,
        add_grid: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.width = int(width)
        self.n_layers = int(n_layers)
        self.padding = int(padding)
        self.add_grid = bool(add_grid)

        lift_in = self.in_channels + (2 if self.add_grid else 0)
        self.lift = nn.Conv2d(lift_in, self.width, kernel_size=1)

        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(self.width, self.width, self.modes1, self.modes2) for _ in range(self.n_layers)]
        )
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(self.width, self.width, kernel_size=1) for _ in range(self.n_layers)]
        )
        self.proj = nn.Sequential(
            nn.Conv2d(self.width, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, self.out_channels, kernel_size=1),
        )

    @staticmethod
    def _grid_channels(batch_size: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype).view(1, 1, height, 1).expand(batch_size, 1, height, width)
        xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype).view(1, 1, 1, width).expand(batch_size, 1, height, width)
        return torch.cat((ys, xs), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.add_grid:
            grid = self._grid_channels(x.shape[0], x.shape[-2], x.shape[-1], x.device, x.dtype)
            x = torch.cat((x, grid), dim=1)
        h = self.lift(x)
        if self.padding > 0:
            h = F.pad(h, (0, self.padding, 0, self.padding))

        for idx, (spec_conv, pw_conv) in enumerate(zip(self.spectral_layers, self.pointwise_layers)):
            h_next = spec_conv(h) + pw_conv(h)
            if idx < self.n_layers - 1:
                h_next = F.gelu(h_next)
            h = h_next

        if self.padding > 0:
            h = h[..., : h.shape[-2] - self.padding, : h.shape[-1] - self.padding]
        return self.proj(h)


class SpatialFNO(nn.Module):
    """Resolution-independent FNO2d baseline mirroring ``SpatialUNet``'s interface."""

    def __init__(
        self,
        task: str = "sr",
        *,
        modes1: int = 24,
        modes2: int = 24,
        width: int = 64,
        n_layers: int = 4,
        padding: int = 8,
        residual: bool = True,
    ) -> None:
        super().__init__()
        if task not in {"sr", "sensors", "inpaint"}:
            raise ValueError("task must be 'sr', 'sensors', or 'inpaint'")
        self.task = task
        self.residual = bool(residual)
        in_ch = 2 if task in {"sensors", "inpaint"} else 1
        self.fno = FNO2d(
            in_channels=in_ch,
            out_channels=1,
            modes1=modes1,
            modes2=modes2,
            width=width,
            n_layers=n_layers,
            padding=padding,
            add_grid=True,
        )

    def forward(self, observation: torch.Tensor, operator: Any) -> torch.Tensor:
        if getattr(operator, "task", self.task) != self.task:
            raise ValueError("operator task does not match this SpatialFNO")

        if self.task == "sensors":
            vor = voronoi_interpolate(
                observation,
                operator.sensor_coords_xy,
                height=int(operator.height),
                width=int(operator.width),
            )
            if vor.shape[1] != 1:
                raise ValueError("SpatialFNO supports single-channel observations only")
            known = operator.mask(vor)[:, :1].to(device=vor.device, dtype=vor.dtype)
            pred = self.fno(torch.cat((vor, known), dim=1))
            return (vor + pred) if self.residual else pred

        if observation.ndim != 4 or observation.shape[1] != 1:
            raise ValueError("observation must have shape [B,1,H,W]")

        if self.task == "inpaint":
            known = operator.mask(observation).to(device=observation.device, dtype=torch.bool)
            if known.shape != observation.shape:
                raise ValueError("operator mask must match the observation shape")
            pred = self.fno(torch.cat((observation, known.to(observation.dtype)), dim=1))
            return torch.where(known, observation, pred)

        scale = int(operator.scale)
        if scale <= 0:
            raise ValueError("operator.scale must be positive")
        target_size = (observation.shape[-2] * scale, observation.shape[-1] * scale)
        baseline = F.interpolate(observation, size=target_size, mode="bicubic", align_corners=False)
        pred = self.fno(baseline)
        return (baseline + pred) if self.residual else pred


__all__ = ["FNO2d", "SpatialFNO", "SpectralConv2d"]
