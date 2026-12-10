"""Deterministic, leak-free FlameDiff dataset supporting single- or multi-field channels."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

DATA_SUBDIR = "9cases_slice_5_200_192_256"
FRAME_COUNT = 200
FRAME_SHAPE = (192, 256)
SUPPORTED_FIELDS = ("T", "OH", "HO2")


def _resolve_data_root(cache_path: str | Path) -> Path:
    root = Path(cache_path).expanduser()
    if (root / DATA_SUBDIR).is_dir():
        return root / DATA_SUBDIR
    if root.is_dir():
        return root
    raise FileNotFoundError(f"Dataset directory not found: {root}")


def _discover_entries(
    data_root: Path,
    fields: Tuple[str, ...],
    holdout_cases: Tuple[str, ...] = (),
) -> Tuple[List[dict], List[dict]]:
    case_dirs = sorted(
        (p for p in data_root.iterdir() if p.is_dir() and re.fullmatch(r"T\d+", p.name)),
        key=lambda p: p.name,
    )
    if not case_dirs:
        raise ValueError(f"No T<number> case directories found under {data_root}")

    holdout_set = set(holdout_cases)
    available_cases = {p.name for p in case_dirs}
    unknown = sorted(holdout_set - available_cases)
    if unknown:
        raise ValueError(f"Unknown holdout_cases {unknown}; available: {sorted(available_cases)}")

    main_entries: List[dict] = []
    holdout_entries: List[dict] = []
    for case_dir in case_dirs:
        slices = sorted(
            (
                p for p in case_dir.iterdir()
                if p.is_dir() and re.fullmatch(r"grade_192_256_npdata_\d+", p.name)
            ),
            key=lambda p: int(p.name.rsplit("_", 1)[1]),
        )
        if not slices:
            raise ValueError(f"No 192x256 slice directories found under {case_dir}")
        for slice_dir in slices:
            field_paths: Dict[str, Path] = {}
            for fname in fields:
                fpath = slice_dir / f"{fname}.npy"
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing field array: {fpath}")
                arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
                if arr.shape != (FRAME_COUNT, *FRAME_SHAPE):
                    raise ValueError(f"{fpath} has shape {arr.shape}, expected {(FRAME_COUNT, *FRAME_SHAPE)}")
                field_paths[fname] = fpath
            entry = {
                "case": case_dir.name,
                "slice": slice_dir.name,
                "field_paths": field_paths,
            }
            if case_dir.name in holdout_set:
                holdout_entries.append(entry)
            else:
                main_entries.append(entry)

    if not main_entries:
        raise ValueError("holdout_cases cannot exclude all available cases")
    return main_entries, holdout_entries


def compute_train_stats(
    cache_path: str | Path,
    *,
    fields: Sequence[str] = ("T",),
    train_frames: Tuple[int, int] = (0, 130),
    holdout_cases: Sequence[str] = (),
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Dict[str, float]]]:
    """Compute per-field (min, max) and mean/std strictly from training frames."""
    field_tuple = tuple(fields)
    data_root = _resolve_data_root(cache_path)
    entries, _ = _discover_entries(data_root, field_tuple, tuple(sorted(set(holdout_cases))))
    start, stop = int(train_frames[0]), int(train_frames[1])

    ranges: Dict[str, Tuple[float, float]] = {}
    stats: Dict[str, Dict[str, float]] = {}
    for fname in field_tuple:
        low, high = float("inf"), float("-inf")
        total_sum = 0.0
        total_sq = 0.0
        total_count = 0
        for entry in entries:
            arr = np.load(entry["field_paths"][fname], mmap_mode="r", allow_pickle=False)
            frames = np.asarray(arr[start:stop], dtype=np.float64)
            low = min(low, float(frames.min()))
            high = max(high, float(frames.max()))
            total_sum += float(frames.sum())
            total_sq += float(np.square(frames).sum())
            total_count += int(frames.size)
        span = high - low
        if span <= 0.0:
            raise ValueError(f"Degenerate range for field {fname}: ({low}, {high})")
        mean_v = total_sum / total_count
        std_v = float(np.sqrt(max(total_sq / total_count - mean_v * mean_v, 0.0)))
        ranges[fname] = (low, high)
        stats[fname] = {
            "min": low,
            "max": high,
            "span": span,
            "mean": mean_v,
            "std": std_v,
            "norm_mean": (mean_v - low) / span,
            "norm_std": std_v / span,
        }
    return ranges, stats


class FlameDiffDataset(Dataset):
    """Leak-free single/multi-field FlameDiff dataset with deterministic temporal splits.

    Returns ``[C, 192, 256]`` float32 tensors. If ``field_ranges`` is given, each
    channel is linearly normalized to ``[0, 1]`` using training-set bounds.
    """

    def __init__(
        self,
        cache_path: str | Path,
        *,
        fields: Sequence[str] = ("T",),
        split: str = "train",
        frame_range: Optional[Tuple[int, int]] = None,
        field_ranges: Optional[Mapping[str, Sequence[float]]] = None,
        holdout_cases: Sequence[str] = (),
        normalize: bool = True,
    ):
        super().__init__()
        self.fields = tuple(fields)
        for fn in self.fields:
            if fn not in SUPPORTED_FIELDS:
                raise ValueError(f"Unsupported field {fn!r}; expected subset of {SUPPORTED_FIELDS}")
        self.split = str(split)
        self.holdout_cases = tuple(sorted(set(holdout_cases)))
        self.data_root = _resolve_data_root(cache_path)

        default_ranges = {"train": (0, 130), "val": (140, 160), "test": (170, 200), "holdout": (170, 200)}
        if frame_range is None:
            if self.split not in default_ranges:
                raise ValueError(f"Unknown split {self.split!r}; expected one of {tuple(default_ranges)}")
            self.frame_range = default_ranges[self.split]
        else:
            self.frame_range = (int(frame_range[0]), int(frame_range[1]))

        main_entries, holdout_entries = _discover_entries(self.data_root, self.fields, self.holdout_cases)
        if self.split == "holdout":
            if not holdout_entries:
                raise ValueError("split='holdout' requires non-empty holdout_cases")
            self.entries = holdout_entries
        else:
            self.entries = main_entries

        self.normalize = bool(normalize)
        if field_ranges is not None:
            self.field_ranges: Dict[str, Tuple[float, float]] = {
                fn: (float(field_ranges[fn][0]), float(field_ranges[fn][1])) for fn in self.fields
            }
            self.channel_stats: Optional[Dict[str, Dict[str, float]]] = None
        elif self.normalize:
            self.field_ranges, self.channel_stats = compute_train_stats(
                self.data_root,
                fields=self.fields,
                train_frames=default_ranges["train"],
                holdout_cases=self.holdout_cases,
            )
        else:
            self.field_ranges = {}
            self.channel_stats = None

        self._samples: List[Tuple[int, int]] = [
            (entry_idx, frame_idx)
            for entry_idx in range(len(self.entries))
            for frame_idx in range(self.frame_range[0], self.frame_range[1])
        ]
        self._memmaps: Dict[str, np.ndarray] = {}

    def max_min(self) -> Tuple[float, float]:
        """Legacy helper for single-field datasets: returns (max, min) of primary field."""
        lo, hi = self.field_ranges[self.fields[0]]
        return hi, lo

    def sample_meta(self, idx: int) -> dict:
        entry_idx, frame_idx = self._samples[idx]
        entry = self.entries[entry_idx]
        return {"case": entry["case"], "slice": entry["slice"], "frame": frame_idx}

    def test9_indices(self) -> List[int]:
        """Return the canonical 9-case balanced indices (middle slice, middle frame)."""
        by_case: Dict[str, List[int]] = {}
        for i, (e_idx, f_idx) in enumerate(self._samples):
            entry = self.entries[e_idx]
            by_case.setdefault(entry["case"], []).append((entry["slice"], f_idx, i))
        chosen: List[int] = []
        mid_frame = (self.frame_range[0] + self.frame_range[1]) // 2
        for case in sorted(by_case):
            rows = by_case[case]
            slices = sorted({r[0] for r in rows}, key=lambda s: int(s.rsplit("_", 1)[1]))
            mid_slice = slices[len(slices) // 2]
            match = [idx for sl, fr, idx in rows if sl == mid_slice and fr == mid_frame]
            chosen.append(match[0] if match else rows[len(rows) // 2][2])
        return chosen

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        entry_idx, frame_idx = self._samples[idx]
        entry = self.entries[entry_idx]
        channels: List[np.ndarray] = []
        for fn in self.fields:
            path = entry["field_paths"][fn]
            key = str(path)
            if key not in self._memmaps:
                self._memmaps[key] = np.load(path, mmap_mode="r", allow_pickle=False)
            frame = np.array(self._memmaps[key][frame_idx], dtype=np.float32, copy=True)
            if self.normalize and fn in self.field_ranges:
                lo, hi = self.field_ranges[fn]
                frame = (frame - lo) / (hi - lo)
            channels.append(frame)
        return torch.from_numpy(np.stack(channels, axis=0))
