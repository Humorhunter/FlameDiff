"""Linear observation operators for single- and multi-field spatial latent-MMPS reconstruction.

All image tensors use ``[batch, num_channels, height, width]`` in the same
units/normalization as the autoencoder input.  The operators are linear in the
image and expose ``measure`` (A) and its exact Euclidean adjoint ``adjoint``
(A^T), which MMPS composes with the latent decoder.

Channel-selective observations (``observed_channels``) allow a single shared
multi-field prior (e.g. ``(T, OH, HO2)``) to solve both matched multi-channel
reconstruction and incomplete-physics cross-field inversion (e.g. observing
only ``T`` or only ``OH`` to infer unmeasured radical fields) without retraining.
"""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_SENSOR_COORDS_XY: tuple[tuple[int, int], ...] = (
    (20, 95),
    (70, 95),
    (110, 80),
    (110, 110),
    (160, 75),
    (160, 120),
    (200, 75),
    (200, 120),
)


class SpatialObservation:
    """Task-agnostic single- or multi-field spatial measurement operator.

    Args:
        task: ``"sensors"``, ``"inpaint"``, or ``"sr"``.
        sensor_coords_xy: Exactly eight distinct ``(x, y)`` integer locations.
            Defaults to the coordinates in ``config/default_training.yaml``.
        num_channels: Total number of physical channels in the full field
            (default ``1`` for single-channel temperature; ``3`` for ``(T, OH, HO2)``).
        observed_channels: Subset of channel indices ``[0, num_channels)`` that
            are actually observed. Defaults to all channels.
    """

    FIELD_SHAPE = (1, 192, 256)
    SCALE = 4
    HOLE_BOUNDS = (48, 144, 64, 192)

    def __init__(
        self,
        task: str,
        *,
        sensor_coords_xy: Sequence[Sequence[int]] | None = None,
        allow_variable_sensors: bool = False,
        hole_bounds: tuple[int, int, int, int] | None = None,
        known_mask: torch.Tensor | np.ndarray | None = None,
        num_channels: int = 1,
        observed_channels: Sequence[int] | None = None,
        sr_scale: int = SCALE,
    ) -> None:
        if not isinstance(task, str) or task not in {"sensors", "inpaint", "sr"}:
            raise ValueError("task must be one of: sensors, inpaint, sr")
        if isinstance(num_channels, bool) or not isinstance(num_channels, Integral) or num_channels < 1:
            raise ValueError("num_channels must be a positive integer")
        if isinstance(sr_scale, bool) or not isinstance(sr_scale, Integral) or sr_scale < 1:
            raise ValueError("sr_scale must be a positive integer")
        self.task = task
        self.num_channels = int(num_channels)

        if observed_channels is None:
            self.observed_channels: tuple[int, ...] = tuple(range(self.num_channels))
        else:
            parsed = []
            for ch in observed_channels:
                if isinstance(ch, bool) or not isinstance(ch, Integral):
                    raise ValueError("observed_channels must contain integer channel indices")
                ch_int = int(ch)
                if not 0 <= ch_int < self.num_channels:
                    raise ValueError(f"observed channel index {ch_int} out of range [0, {self.num_channels})")
                if ch_int not in parsed:
                    parsed.append(ch_int)
            if not parsed:
                raise ValueError("observed_channels must contain at least one channel")
            self.observed_channels = tuple(parsed)
        self.num_observed_channels = len(self.observed_channels)

        self.field_shape = (self.num_channels, self.FIELD_SHAPE[1], self.FIELD_SHAPE[2])
        _, self.height, self.width = self.field_shape
        if self.height % int(sr_scale) != 0 or self.width % int(sr_scale) != 0:
            raise ValueError(
                f"sr_scale={sr_scale} must evenly divide field dimensions ({self.height}, {self.width})"
            )
        self.scale = int(sr_scale)

        if known_mask is not None and hole_bounds is not None:
            raise ValueError("Cannot specify both hole_bounds and known_mask")
        self._custom_known_mask_cpu: torch.Tensor | None = None
        if known_mask is not None:
            km = torch.as_tensor(known_mask, dtype=torch.bool).cpu()
            if km.shape != (self.height, self.width):
                raise ValueError(f"known_mask must have shape ({self.height}, {self.width}); got {tuple(km.shape)}")
            if not bool(km.any().item()) or not bool((~km).any().item()):
                raise ValueError("known_mask must contain both observed (True) and missing (False) pixels")
            self._custom_known_mask_cpu = km
            self.y0, self.y1, self.x0, self.x1 = self.HOLE_BOUNDS
        elif hole_bounds is not None:
            if len(hole_bounds) != 4 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in hole_bounds):
                raise ValueError("hole_bounds must be four integers (y0, y1, x0, x1)")
            y0, y1, x0, x1 = (int(v) for v in hole_bounds)
            if not (0 <= y0 < y1 <= self.height and 0 <= x0 < x1 <= self.width):
                raise ValueError(f"hole_bounds {(y0, y1, x0, x1)} out of range for ({self.height}, {self.width})")
            if y0 == 0 and y1 == self.height and x0 == 0 and x1 == self.width:
                raise ValueError("hole_bounds cannot mask the entire image")
            self.y0, self.y1, self.x0, self.x1 = y0, y1, x0, x1
        else:
            self.y0, self.y1, self.x0, self.x1 = self.HOLE_BOUNDS

        coords_input = DEFAULT_SENSOR_COORDS_XY if sensor_coords_xy is None else sensor_coords_xy
        try:
            coords = tuple(tuple(point) for point in coords_input)
        except TypeError as exc:
            raise ValueError("sensor_coords_xy must contain (x, y) integer pairs") from exc
        if not allow_variable_sensors:
            if len(coords) != 8 or any(len(point) != 2 for point in coords):
                raise ValueError("sensor_coords_xy must contain exactly eight (x, y) pairs")
        else:
            if not (1 <= len(coords) <= self.height * self.width) or any(len(point) != 2 for point in coords):
                raise ValueError("sensor_coords_xy must contain between 1 and H*W (x, y) pairs")
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for point in coords
            for value in point
        ):
            raise ValueError("sensor coordinates must be integers")
        self.sensor_coords_xy = tuple((int(x), int(y)) for x, y in coords)
        self.num_sensors = len(self.sensor_coords_xy)
        if len(set(self.sensor_coords_xy)) != self.num_sensors:
            raise ValueError("sensor coordinates must be distinct")
        if any(
            not (0 <= x < self.width and 0 <= y < self.height)
            for x, y in self.sensor_coords_xy
        ):
            raise ValueError("sensor coordinates must lie inside field_shape")

        self._sensor_indices_cpu = tuple(y * self.width + x for x, y in self.sensor_coords_xy)
        self._sensor_indices_cache: dict[torch.device, torch.Tensor] = {}
        self._obs_channel_indices_cache: dict[torch.device, torch.Tensor] = {}
        self._sensor_pixel_mask_cache: dict[torch.device, torch.Tensor] = {}
        self._base_mask_cache: dict[torch.device, torch.Tensor] = {}
        self._obs_spatial_mask_cache: dict[torch.device, torch.Tensor] = {}

    @classmethod
    def from_random_sensors(
        cls,
        *,
        num_sensors: int | None = None,
        sparsity: float | None = None,
        seed: int = 0,
        num_channels: int = 1,
        observed_channels: Sequence[int] | None = None,
    ) -> "SpatialObservation":
        """Construct a sparse sensor operator with random uniform spatial sampling."""
        if (num_sensors is None) == (sparsity is None):
            raise ValueError("Specify exactly one of num_sensors or sparsity")
        _, h, w = cls.FIELD_SHAPE
        total = h * w
        if sparsity is not None:
            if not (0.0 < float(sparsity) < 1.0):
                raise ValueError("sparsity must lie strictly in (0, 1)")
            k = max(1, min(total, int(round(float(sparsity) * total))))
        else:
            if isinstance(num_sensors, bool) or not isinstance(num_sensors, Integral) or not (1 <= int(num_sensors) <= total):
                raise ValueError(f"num_sensors must be an integer in [1, {total}]")
            k = int(num_sensors)
        rng = np.random.default_rng(int(seed))
        flat_idx = np.sort(rng.choice(total, size=k, replace=False))
        coords = tuple((int(idx % w), int(idx // w)) for idx in flat_idx)
        return cls(
            "sensors",
            sensor_coords_xy=coords,
            allow_variable_sensors=True,
            num_channels=num_channels,
            observed_channels=observed_channels,
        )

    @classmethod
    def from_random_inpaint(
        cls,
        *,
        box_hw: tuple[int, int] = (64, 64),
        num_boxes: int = 1,
        seed: int = 0,
        margin: int = 8,
        num_channels: int = 1,
        observed_channels: Sequence[int] | None = None,
    ) -> "SpatialObservation":
        """Construct an inpainting operator with random rectangular damaged region(s)."""
        _, h, w = cls.FIELD_SHAPE
        bh, bw = int(box_hw[0]), int(box_hw[1])
        m = int(margin)
        if bh <= 0 or bw <= 0 or bh >= h - 2 * m or bw >= w - 2 * m:
            raise ValueError(f"Invalid box_hw={box_hw} with margin={margin} for ({h}, {w})")
        if int(num_boxes) < 1:
            raise ValueError("num_boxes must be >= 1")
        rng = np.random.default_rng(int(seed))
        mask = np.ones((h, w), dtype=bool)
        for _ in range(int(num_boxes)):
            y0 = int(rng.integers(m, h - m - bh + 1))
            x0 = int(rng.integers(m, w - m - bw + 1))
            mask[y0 : y0 + bh, x0 : x0 + bw] = False
        return cls(
            "inpaint",
            known_mask=mask,
            num_channels=num_channels,
            observed_channels=observed_channels,
        )

    @classmethod
    def from_stripe_inpaint(
        cls,
        *,
        orientation: str = "vertical",
        width: int = 32,
        num_stripes: int = 2,
        seed: int = 0,
        num_channels: int = 1,
        observed_channels: Sequence[int] | None = None,
    ) -> "SpatialObservation":
        """Construct an inpainting operator simulating optical/laser shadow stripes."""
        if orientation not in {"vertical", "horizontal"}:
            raise ValueError("orientation must be 'vertical' or 'horizontal'")
        _, h, w = cls.FIELD_SHAPE
        sw = int(width)
        ns = int(num_stripes)
        dim = w if orientation == "vertical" else h
        if sw <= 0 or ns < 1 or sw * ns >= dim:
            raise ValueError(f"Invalid stripe width={sw}, num_stripes={ns} for dim={dim}")
        rng = np.random.default_rng(int(seed))
        mask = np.ones((h, w), dtype=bool)
        starts = np.linspace(16, dim - 16 - sw, ns, dtype=int) if ns > 1 else np.array([rng.integers(16, dim - 16 - sw + 1)])
        jitter = rng.integers(-6, 7, size=len(starts))
        for st, jt in zip(starts, jitter):
            s = max(4, min(dim - 4 - sw, int(st + jt)))
            if orientation == "vertical":
                mask[:, s : s + sw] = False
            else:
                mask[s : s + sw, :] = False
        return cls(
            "inpaint",
            known_mask=mask,
            num_channels=num_channels,
            observed_channels=observed_channels,
        )

    def _sensor_indices(self, device: torch.device) -> torch.Tensor:
        indices = self._sensor_indices_cache.get(device)
        if indices is None:
            indices = torch.tensor(self._sensor_indices_cpu, dtype=torch.long, device=device)
            self._sensor_indices_cache[device] = indices
        return indices

    def _obs_channel_indices(self, device: torch.device) -> torch.Tensor:
        indices = self._obs_channel_indices_cache.get(device)
        if indices is None:
            indices = torch.tensor(self.observed_channels, dtype=torch.long, device=device)
            self._obs_channel_indices_cache[device] = indices
        return indices

    def _sensor_pixel_mask(self, device: torch.device) -> torch.Tensor:
        pixel_mask = self._sensor_pixel_mask_cache.get(device)
        if pixel_mask is None:
            indices = self._sensor_indices(device)
            pixel_mask = torch.zeros(
                (1, 1, self.height * self.width), dtype=torch.bool, device=device
            ).scatter(2, indices.view(1, 1, -1), True)
            self._sensor_pixel_mask_cache[device] = pixel_mask
        return pixel_mask

    def _obs_spatial_mask(self, device: torch.device) -> torch.Tensor:
        """Spatial bool mask of shape [1, 1, H, W] for observed channels."""
        mask = self._obs_spatial_mask_cache.get(device)
        if mask is None:
            if self.task == "inpaint":
                if self._custom_known_mask_cpu is not None:
                    mask = self._custom_known_mask_cpu.to(device=device).view(1, 1, self.height, self.width)
                else:
                    mask = torch.ones((1, 1, self.height, self.width), dtype=torch.bool, device=device)
                    mask[..., self.y0:self.y1, self.x0:self.x1] = False
            elif self.task == "sensors":
                mask = torch.zeros((1, 1, self.height, self.width), dtype=torch.bool, device=device)
                ys = torch.tensor([y for _, y in self.sensor_coords_xy], dtype=torch.long, device=device)
                xs = torch.tensor([x for x, _ in self.sensor_coords_xy], dtype=torch.long, device=device)
                mask[:, 0, ys, xs] = True
            else:
                mask = torch.ones((1, 1, self.height, self.width), dtype=torch.bool, device=device)
            self._obs_spatial_mask_cache[device] = mask
        return mask

    def _base_mask(self, device: torch.device) -> torch.Tensor:
        """Full-field bool mask of shape [1, num_channels, H, W]."""
        mask = self._base_mask_cache.get(device)
        if mask is None:
            spatial = self._obs_spatial_mask(device)
            mask = torch.zeros(
                (1, self.num_channels, self.height, self.width), dtype=torch.bool, device=device
            )
            for ch in self.observed_channels:
                mask[:, ch : ch + 1] = spatial
            self._base_mask_cache[device] = mask
        return mask

    @property
    def shape(self) -> tuple[int, ...]:
        """Observation shape excluding batch."""
        if self.task == "sensors":
            if self.num_channels == 1:
                return (self.num_sensors,)
            return (self.num_observed_channels, self.num_sensors)
        if self.task == "inpaint":
            return (self.num_observed_channels, self.height, self.width)
        return (self.num_observed_channels, self.height // self.scale, self.width // self.scale)

    @property
    def measured_count(self) -> int:
        """Number of scalar measurements per sample."""
        if self.task == "sensors":
            return self.num_sensors * self.num_observed_channels
        if self.task == "inpaint":
            if self._custom_known_mask_cpu is not None:
                return int(self._custom_known_mask_cpu.sum().item()) * self.num_observed_channels
            return (self.height * self.width - (self.y1 - self.y0) * (self.x1 - self.x0)) * self.num_observed_channels
        return (self.height // self.scale) * (self.width // self.scale) * self.num_observed_channels

    def _check_image(self, field: torch.Tensor) -> None:
        if not isinstance(field, torch.Tensor):
            raise TypeError("field must be a torch.Tensor")
        if field.ndim != 4 or tuple(field.shape[1:]) != self.field_shape:
            raise ValueError(
                f"field must have shape [B, {self.field_shape[0]}, "
                f"{self.height}, {self.width}]"
            )
        if field.shape[0] <= 0:
            raise ValueError("field batch must not be empty")
        if not torch.is_floating_point(field):
            raise TypeError("field must have a real floating-point dtype")

    def _check_observation(self, observation: torch.Tensor, batch_size: int | None = None) -> None:
        if not isinstance(observation, torch.Tensor):
            raise TypeError("observation must be a torch.Tensor")
        if observation.ndim != len(self.shape) + 1 or tuple(observation.shape[1:]) != self.shape:
            raise ValueError(f"observation must have shape [B, {', '.join(map(str, self.shape))}]")
        if observation.shape[0] <= 0:
            raise ValueError("observation batch must not be empty")
        if batch_size is not None and observation.shape[0] != batch_size:
            raise ValueError("field and observation batch sizes must match")
        if not torch.is_floating_point(observation):
            raise TypeError("observation must have a real floating-point dtype")

    def validate_field(self, field: torch.Tensor, *, finite: bool = True) -> torch.Tensor:
        """Validate an image, including finite values by default; return it."""
        self._check_image(field)
        if finite and not bool(torch.isfinite(field).all().item()):
            raise ValueError("field contains NaN or infinite values")
        return field

    def observation_mask(self, observation: torch.Tensor) -> torch.Tensor:
        """Return bool mask matching an inpainting observation's shape [B, C_obs, H, W]."""
        self._check_observation(observation)
        if self.task != "inpaint":
            return torch.ones_like(observation, dtype=torch.bool)
        return self._obs_spatial_mask(observation.device).expand(
            observation.shape[0], self.num_observed_channels, -1, -1
        ).clone()

    def validate_observation(
        self,
        observation: torch.Tensor,
        *,
        batch_size: int | None = None,
        reference: torch.Tensor | None = None,
        finite: bool = True,
    ) -> torch.Tensor:
        """Validate an observation; missing inpaint cells may contain NaN/Inf."""
        self._check_observation(observation, batch_size=batch_size)
        if reference is not None:
            self._check_image(reference)
            if observation.shape[0] != reference.shape[0]:
                raise ValueError("field and observation batch sizes must match")
            if observation.device != reference.device or observation.dtype != reference.dtype:
                raise ValueError("field and observation must have the same device and dtype")
        if finite:
            if self.task == "inpaint":
                known = self.observation_mask(observation)
                values = observation.masked_select(known)
                is_finite = torch.isfinite(values).all()
            else:
                is_finite = torch.isfinite(observation).all()
            if not bool(is_finite.item()):
                raise ValueError("observation contains NaN or infinite measured values")
        return observation

    def mask(self, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Return image-space bool mask (True where the field is observed).

        Returns shape ``[B, num_channels, H, W]``. Unobserved channels are
        False everywhere.
        """
        if reference is None:
            batch_size, device = 1, torch.device("cpu")
        else:
            self._check_image(reference)
            batch_size, device = reference.shape[0], reference.device

        return self._base_mask(device).expand(batch_size, -1, -1, -1).clone()

    def _select_observed_channels(self, field: torch.Tensor) -> torch.Tensor:
        if self.num_observed_channels == self.num_channels and self.observed_channels == tuple(range(self.num_channels)):
            return field
        return field.index_select(1, self._obs_channel_indices(field.device))

    def measure(self, field: torch.Tensor) -> torch.Tensor:
        """Apply ``A`` to a batch of fields while preserving gradients."""
        self._check_image(field)
        selected = self._select_observed_channels(field)
        if self.task == "sensors":
            indices = self._sensor_indices(field.device)
            values = selected.flatten(2).index_select(2, indices)  # [B, C_obs, 8]
            if self.num_channels == 1:
                return values[:, 0]
            return values
        if self.task == "inpaint":
            zero = torch.zeros((), dtype=field.dtype, device=field.device)
            return torch.where(self._obs_spatial_mask(field.device), selected, zero)
        return F.avg_pool2d(selected, kernel_size=self.scale, stride=self.scale)

    def _scatter_observed_channels(self, obs_full_spatial: torch.Tensor) -> torch.Tensor:
        if self.num_observed_channels == self.num_channels and self.observed_channels == tuple(range(self.num_channels)):
            return obs_full_spatial
        out = torch.zeros(
            (obs_full_spatial.shape[0], self.num_channels, self.height, self.width),
            dtype=obs_full_spatial.dtype,
            device=obs_full_spatial.device,
        )
        ch_idx = self._obs_channel_indices(obs_full_spatial.device).view(1, -1, 1, 1).expand_as(obs_full_spatial)
        return out.scatter(1, ch_idx, obs_full_spatial)

    def adjoint(self, observation: torch.Tensor) -> torch.Tensor:
        """Apply the exact Euclidean adjoint ``A^T`` in image space."""
        self._check_observation(observation)
        batch_size = observation.shape[0]
        if self.task == "sensors":
            obs_3d = observation.unsqueeze(1) if self.num_channels == 1 else observation
            flat = torch.zeros(
                (batch_size, self.num_observed_channels, self.height * self.width),
                dtype=observation.dtype,
                device=observation.device,
            )
            indices = self._sensor_indices(observation.device).view(1, 1, -1).expand(
                batch_size, self.num_observed_channels, -1
            )
            flat = flat.scatter(2, indices, obs_3d)
            spatial = flat.reshape(batch_size, self.num_observed_channels, self.height, self.width)
            return self._scatter_observed_channels(spatial)
        if self.task == "inpaint":
            zero = torch.zeros((), dtype=observation.dtype, device=observation.device)
            spatial = torch.where(self._obs_spatial_mask(observation.device), observation, zero)
            return self._scatter_observed_channels(spatial)
        repeated = observation.repeat_interleave(self.scale, dim=-2)
        repeated = repeated.repeat_interleave(self.scale, dim=-1)
        return self._scatter_observed_channels(repeated / (self.scale**2))

    def project(self, field: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
        """Project ``field`` onto ``A(x) = observation`` on observed channels only."""
        self._check_image(field)
        self._check_observation(observation, batch_size=field.shape[0])
        if observation.device != field.device or observation.dtype != field.dtype:
            raise ValueError("field and observation must have the same device and dtype")

        if self.task == "sensors":
            obs_3d = observation.unsqueeze(1) if self.num_channels == 1 else observation
            indices = self._sensor_indices(field.device)
            pixel_mask = self._sensor_pixel_mask(field.device)
            selected = self._select_observed_channels(field).flatten(2)
            measured = torch.zeros_like(selected).scatter(
                2, indices.view(1, 1, -1).expand(field.shape[0], self.num_observed_channels, -1), obs_3d
            )
            updated_obs = torch.where(pixel_mask, measured, selected).reshape(
                field.shape[0], self.num_observed_channels, self.height, self.width
            )
        elif self.task == "inpaint":
            selected = self._select_observed_channels(field)
            updated_obs = torch.where(self._obs_spatial_mask(field.device), observation, selected)
        else:
            discrepancy = observation - self.measure(field)
            correction = discrepancy.repeat_interleave(self.scale, dim=-2)
            correction = correction.repeat_interleave(self.scale, dim=-1)
            updated_obs = self._select_observed_channels(field) + correction

        if self.num_observed_channels == self.num_channels and self.observed_channels == tuple(range(self.num_channels)):
            return updated_obs
        ch_idx = self._obs_channel_indices(field.device).view(1, -1, 1, 1).expand_as(updated_obs)
        return field.scatter(1, ch_idx, updated_obs)


__all__ = ["DEFAULT_SENSOR_COORDS_XY", "SpatialObservation"]
