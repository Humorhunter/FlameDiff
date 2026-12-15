"""Single-frame spatial reconstruction baselines for FlameDiff."""

from typing import Any, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def voronoi_interpolate(
    sensor_values: torch.Tensor,
    sensor_coords_xy: Sequence[Sequence[int]],
    *,
    height: int = 192,
    width: int = 256,
) -> torch.Tensor:
    """Nearest-neighbor (Voronoi tessellation) gridding from sparse sensor observations.

    Accepts ``sensor_values`` of shape ``[B, K]`` or ``[B, C, K]`` and returns ``[B, C, H, W]``
    on the same device and dtype.
    """
    if sensor_values.ndim == 2:
        vals = sensor_values.unsqueeze(1)
    elif sensor_values.ndim == 3:
        vals = sensor_values
    else:
        raise ValueError(f"sensor_values must have shape [B, K] or [B, C, K]; got {tuple(sensor_values.shape)}")
    coords = np.asarray(sensor_coords_xy, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] != vals.shape[-1]:
        raise ValueError("sensor_coords_xy length must match sensor_values.shape[-1]")

    yy, xx = np.mgrid[0:height, 0:width]
    grid_pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    tree = cKDTree(coords)
    _, nn_idx = tree.query(grid_pts, k=1)
    idx_t = torch.from_numpy(nn_idx.astype(np.int64)).to(device=vals.device)
    gridded = vals.index_select(2, idx_t)
    return gridded.reshape(vals.shape[0], vals.shape[1], height, width)


def idw_interpolate(
    sensor_values: torch.Tensor,
    sensor_coords_xy: Sequence[Sequence[int]],
    *,
    height: int = 192,
    width: int = 256,
    power: float = 2.0,
    k_neighbors: int = 8,
) -> torch.Tensor:
    """Inverse-distance weighting (IDW) interpolation from sparse sensor observations."""
    if sensor_values.ndim == 2:
        vals = sensor_values.unsqueeze(1)
    elif sensor_values.ndim == 3:
        vals = sensor_values
    else:
        raise ValueError(f"sensor_values must have shape [B, K] or [B, C, K]; got {tuple(sensor_values.shape)}")
    n_sensors = vals.shape[-1]
    coords = np.asarray(sensor_coords_xy, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] != n_sensors:
        raise ValueError("sensor_coords_xy length must match sensor_values.shape[-1]")

    k_eff = min(int(k_neighbors), n_sensors)
    yy, xx = np.mgrid[0:height, 0:width]
    grid_pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    tree = cKDTree(coords)
    dists, nn_idx = tree.query(grid_pts, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        nn_idx = nn_idx[:, None]

    exact = dists[:, 0] < 1e-12
    weights = np.zeros_like(dists, dtype=np.float64)
    safe_d = np.maximum(dists[~exact], 1e-12)
    w_non = 1.0 / (safe_d ** float(power))
    w_non /= np.sum(w_non, axis=1, keepdims=True)
    weights[~exact] = w_non
    weights[exact, 0] = 1.0

    idx_t = torch.from_numpy(nn_idx.astype(np.int64)).to(device=vals.device)  # [H*W, k]
    w_t = torch.from_numpy(weights.astype(np.float32)).to(device=vals.device, dtype=vals.dtype)  # [H*W, k]
    gathered = vals[:, :, idx_t]  # [B, C, H*W, k]
    out = (gathered * w_t.view(1, 1, height * width, k_eff)).sum(dim=-1)
    return out.reshape(vals.shape[0], vals.shape[1], height, width)


def inpaint_nearest_fill(observation: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
    """Fill arbitrary missing regions in ``[B, C, H, W]`` by Euclidean nearest observed pixel."""
    if observation.shape != known_mask.shape:
        raise ValueError("observation and known_mask must have the same shape")
    result = observation.clone()
    obs_np = observation.detach().cpu().numpy()
    km_np = known_mask.detach().cpu().numpy().astype(bool)
    for b in range(obs_np.shape[0]):
        for c in range(obs_np.shape[1]):
            km = km_np[b, c]
            if np.all(km) or not np.any(km):
                continue
            _, indices = distance_transform_edt(~km, return_distances=True, return_indices=True)
            filled = obs_np[b, c][indices[0], indices[1]]
            result[b, c] = torch.from_numpy(filled).to(device=observation.device, dtype=observation.dtype)
    return result


class SpatialUNet(nn.Module):
    """U-Net baseline for inpainting, spatial super-resolution, or sparse sensors.

    Inputs and outputs use normalized single-channel tensors shaped ``[B,1,H,W]``
    (or ``[B,K]`` / ``[B,1,K]`` sensor readings when ``task='sensors'``).
    For inpainting, ``observation`` is a full-resolution image with its missing
    region zeroed out. The operator supplies a boolean known-pixel mask.
    For super-resolution, ``observation`` is the low-resolution image; a bicubic
    resize is used as a base and the network predicts a residual.
    For sensors, ``observation`` is gridded via Voronoi tessellation and paired
    with the binary sensor mask; the network predicts a residual over Voronoi.
    """

    def __init__(self, task: str, base_channels: int = 32):
        super().__init__()
        if task not in {"inpaint", "sr", "sensors"}:
            raise ValueError("task must be 'inpaint', 'sr', or 'sensors'")
        self.task = task
        input_channels = 2 if task in {"inpaint", "sensors"} else 1
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.enc1 = _DoubleConv(input_channels, channels[0])
        self.enc2 = _DoubleConv(channels[0], channels[1])
        self.enc3 = _DoubleConv(channels[1], channels[2])
        self.enc4 = _DoubleConv(channels[2], channels[3])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(channels[3], channels[3] * 2)
        self.up4 = nn.ConvTranspose2d(channels[3] * 2, channels[3], 2, stride=2)
        self.dec4 = _DoubleConv(channels[3] * 2, channels[3])
        self.up3 = nn.ConvTranspose2d(channels[3], channels[2], 2, stride=2)
        self.dec3 = _DoubleConv(channels[2] * 2, channels[2])
        self.up2 = nn.ConvTranspose2d(channels[2], channels[1], 2, stride=2)
        self.dec2 = _DoubleConv(channels[1] * 2, channels[1])
        self.up1 = nn.ConvTranspose2d(channels[1], channels[0], 2, stride=2)
        self.dec1 = _DoubleConv(channels[0] * 2, channels[0])
        self.output = nn.Conv2d(channels[0], 1, kernel_size=1)

    def _network(self, x: torch.Tensor) -> torch.Tensor:
        first = self.enc1(x)
        second = self.enc2(self.pool(first))
        third = self.enc3(self.pool(second))
        fourth = self.enc4(self.pool(third))
        center = self.bottleneck(self.pool(fourth))
        decoded = self.dec4(torch.cat((self.up4(center), fourth), dim=1))
        decoded = self.dec3(torch.cat((self.up3(decoded), third), dim=1))
        decoded = self.dec2(torch.cat((self.up2(decoded), second), dim=1))
        decoded = self.dec1(torch.cat((self.up1(decoded), first), dim=1))
        return self.output(decoded)

    def forward(self, observation: torch.Tensor, operator: Any) -> torch.Tensor:
        if getattr(operator, "task", self.task) != self.task:
            raise ValueError("operator task does not match this U-Net")

        if self.task == "sensors":
            vor = voronoi_interpolate(
                observation,
                operator.sensor_coords_xy,
                height=int(operator.height),
                width=int(operator.width),
            )
            if vor.shape[1] != 1:
                raise ValueError("SpatialUNet supports single-channel observations only")
            known = operator.mask(vor)[:, :1].to(device=vor.device, dtype=vor.dtype)
            return vor + self._network(torch.cat((vor, known), dim=1))

        if observation.ndim != 4 or observation.shape[1] != 1:
            raise ValueError("observation must have shape [B,1,H,W]")

        if self.task == "inpaint":
            known = operator.mask(observation).to(device=observation.device, dtype=torch.bool)
            if known.shape != observation.shape:
                raise ValueError("operator mask must match the observation shape")
            prediction = self._network(torch.cat((observation, known.to(observation.dtype)), dim=1))
            return torch.where(known, observation, prediction)

        scale = int(operator.scale)
        if scale <= 0:
            raise ValueError("operator.scale must be positive")
        target_size = (observation.shape[-2] * scale, observation.shape[-1] * scale)
        baseline = F.interpolate(observation, size=target_size, mode="bicubic", align_corners=False)
        return baseline + self._network(baseline)


def interpolate(observation: torch.Tensor, operator: Any, method: str) -> torch.Tensor:
    """Return a classical interpolation baseline for the requested task.

    - ``sr``: ``bilinear`` or ``bicubic``.
    - ``sensors``: ``voronoi`` or ``idw``.
    - ``inpaint``: ``harmonic`` (single interior rectangle via DST-I) or ``nearest``
      (arbitrary mask via Euclidean nearest fill).
    """
    task = getattr(operator, "task", None)
    if task == "sensors":
        if method not in {"voronoi", "idw"}:
            raise ValueError("sensors interpolation must be 'voronoi' or 'idw'")
        if method == "voronoi":
            return voronoi_interpolate(
                observation,
                operator.sensor_coords_xy,
                height=int(operator.height),
                width=int(operator.width),
            )
        return idw_interpolate(
            observation,
            operator.sensor_coords_xy,
            height=int(operator.height),
            width=int(operator.width),
        )

    if observation.ndim != 4 or observation.shape[1] < 1:
        raise ValueError("observation must have shape [B,C,H,W] with C >= 1")

    if task == "sr":
        if method not in {"bilinear", "bicubic"}:
            raise ValueError("super-resolution interpolation must be bilinear or bicubic")
        scale = int(operator.scale)
        if scale <= 0:
            raise ValueError("operator.scale must be positive")
        kwargs = {"align_corners": False} if method in {"bilinear", "bicubic"} else {}
        return F.interpolate(observation, scale_factor=scale, mode=method, **kwargs)

    if task != "inpaint" or method not in {"harmonic", "nearest"}:
        raise ValueError("inpainting interpolation must use method='harmonic' or 'nearest'")
    if hasattr(operator, "observation_mask"):
        known = operator.observation_mask(observation).to(device=observation.device, dtype=torch.bool)
    else:
        known = operator.mask(observation).to(device=observation.device, dtype=torch.bool)
    if known.shape != observation.shape:
        raise ValueError("operator mask must match the observation shape")
    if method == "nearest":
        return inpaint_nearest_fill(observation, known)
    missing = ~known
    if not torch.all(missing.flatten(2).any(dim=2)):
        return observation.clone()

    result = observation.clone()
    for batch_index in range(result.shape[0]):
        for ch_index in range(result.shape[1]):
            hole = missing[batch_index, ch_index]
            rows, cols = torch.where(hole)
            top, bottom = int(rows.min()), int(rows.max()) + 1
            left, right = int(cols.min()), int(cols.max()) + 1
            rectangular = torch.zeros_like(hole)
            rectangular[top:bottom, left:right] = True
            if not torch.equal(hole, rectangular):
                raise ValueError("harmonic interpolation requires a rectangular missing region")
            if top == 0 or left == 0 or bottom == hole.shape[0] or right == hole.shape[1]:
                raise ValueError("harmonic interpolation requires known pixels around the hole")

            # Solve the five-point discrete Laplace equation in a separable
            # orthonormal DST-I basis, with the observed ring as Dirichlet data.
            patch = result[
                batch_index,
                ch_index,
                top - 1 : bottom + 1,
                left - 1 : right + 1,
            ]
            height, width = bottom - top, right - left
            rhs = torch.zeros((height, width), dtype=patch.dtype, device=patch.device)
            rhs[0, :] += patch[0, 1:-1]
            rhs[-1, :] += patch[-1, 1:-1]
            rhs[:, 0] += patch[1:-1, 0]
            rhs[:, -1] += patch[1:-1, -1]

            row_indices = torch.arange(1, height + 1, dtype=patch.dtype, device=patch.device)
            row_modes = torch.arange(1, height + 1, dtype=patch.dtype, device=patch.device)
            row_basis = torch.sin(
                torch.pi * row_indices[:, None] * row_modes[None, :] / (height + 1)
            ) * (2.0 / (height + 1)) ** 0.5
            col_indices = torch.arange(1, width + 1, dtype=patch.dtype, device=patch.device)
            col_modes = torch.arange(1, width + 1, dtype=patch.dtype, device=patch.device)
            col_basis = torch.sin(
                torch.pi * col_indices[:, None] * col_modes[None, :] / (width + 1)
            ) * (2.0 / (width + 1)) ** 0.5

            eigenvalues = (
                4.0 * torch.sin(torch.pi * row_modes / (2.0 * (height + 1))).square()[:, None]
                + 4.0 * torch.sin(torch.pi * col_modes / (2.0 * (width + 1))).square()[None, :]
            )
            transformed = row_basis.transpose(0, 1) @ rhs @ col_basis
            solution = row_basis @ (transformed / eigenvalues) @ col_basis.transpose(0, 1)
            result[batch_index, ch_index, top:bottom, left:right] = solution
    return result
