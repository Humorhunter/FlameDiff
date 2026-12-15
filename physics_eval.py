"""Field-agnostic physics, gradient, and 2D Fourier spectral evaluation utilities.

Works on any 2D real scalar field (temperature, velocity components, pressure,
species mass fractions) shaped ``(H, W)`` or ``(N, H, W)``.

Provides:
  - Spatial gradient & high-gradient flame-front metrics (GradMAE, GradMagRMSE,
    top-10% gradient-magnitude flame-front RMSE and GradMAE).
  - Exact 2D Parseval band MSE decomposition (DC, low <= 0.0625, mid (0.0625, 0.125],
    high > 0.125 cycles/pixel) using orthonormal ``fft2``.
  - 2D isotropic radial power spectrum E(k_r), error power spectrum E_err(k_r),
    and high-frequency power retention ratio (pred / GT).
  - Seamless bridge to ``dps_pack/fourier_eval_plus`` (directional PSD, paper27
    spectral NRMSE, and Parseval amplitude-vs-phase error decomposition).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from spatial_eval import _ssim


BAND_LOW_MAX = 0.0625
BAND_MID_MAX = 0.125


def _as_batch_3d(arr: np.ndarray, name: str = "field") -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        a = a[None, :, :]
    if a.ndim != 3 or a.shape[0] == 0 or min(a.shape[1:]) < 2:
        raise ValueError(f"{name} must have shape (H, W) or (N, H, W) with H, W >= 2; got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return a


def nmae_pct(pred: np.ndarray, tgt: np.ndarray) -> float:
    denom = float(np.abs(tgt).sum())
    return float(100.0 * np.abs(pred - tgt).sum() / denom) if denom > 1e-30 else 0.0


def threshold_iou(pred: np.ndarray, tgt: np.ndarray, thresh: float = 1200.0) -> float:
    pm = pred >= thresh
    tm = tgt >= thresh
    union = np.logical_or(pm, tm).sum()
    return float(np.logical_and(pm, tm).sum() / union) if union > 0 else 1.0


def hf_pct_2d(field_2d: np.ndarray, cutoff: float = BAND_MID_MAX) -> float:
    """High-frequency energy percentage (kr >= cutoff) on zero-mean 2D field."""
    x = np.asarray(field_2d, dtype=np.float64)
    x = x - x.mean()
    spec = np.abs(np.fft.fft2(x, norm="ortho")) ** 2
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.fftfreq(x.shape[1])[None, :]
    kr = np.sqrt(fy * fy + fx * fx)
    total = float(spec.sum())
    return float(100.0 * spec[kr >= cutoff].sum() / total) if total > 1e-18 else 0.0


def compute_gradient_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    front_quantile: float = 0.90,
) -> Dict[str, np.ndarray]:
    """Compute per-frame gradient and high-gradient flame-front error metrics.

    Returns dict of 1D float64 arrays of length N:
      grad_mae, grad_mag_mae, grad_mag_rmse, flame_front_rmse, flame_front_grad_mae.
    """
    p = _as_batch_3d(pred, "pred")
    g = _as_batch_3d(gt, "gt")
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != gt shape {g.shape}")

    dy_p = p[:, 1:, :] - p[:, :-1, :]
    dy_g = g[:, 1:, :] - g[:, :-1, :]
    dx_p = p[:, :, 1:] - p[:, :, :-1]
    dx_g = g[:, :, 1:] - g[:, :, :-1]

    grad_mae = 0.5 * (
        np.mean(np.abs(dy_p - dy_g), axis=(1, 2))
        + np.mean(np.abs(dx_p - dx_g), axis=(1, 2))
    )

    # Align gradient magnitude on interior (H-1, W-1) grid
    gmag_p = np.sqrt(dy_p[:, :, :-1] ** 2 + dx_p[:, :-1, :] ** 2)
    gmag_g = np.sqrt(dy_g[:, :, :-1] ** 2 + dx_g[:, :-1, :] ** 2)
    gmag_diff = gmag_p - gmag_g

    grad_mag_mae = np.mean(np.abs(gmag_diff), axis=(1, 2))
    grad_mag_rmse = np.sqrt(np.mean(gmag_diff ** 2, axis=(1, 2)))

    n = p.shape[0]
    front_rmse = np.zeros(n, dtype=np.float64)
    front_grad_mae = np.zeros(n, dtype=np.float64)
    p_int = p[:, :-1, :-1]
    g_int = g[:, :-1, :-1]

    for i in range(n):
        thresh = float(np.quantile(gmag_g[i], front_quantile))
        fmask = gmag_g[i] >= thresh
        if not np.any(fmask):
            fmask = np.ones_like(gmag_g[i], dtype=bool)
        front_rmse[i] = float(np.sqrt(np.mean((p_int[i][fmask] - g_int[i][fmask]) ** 2)))
        front_grad_mae[i] = float(np.mean(np.abs(gmag_diff[i][fmask])))

    return {
        "grad_mae": grad_mae,
        "grad_mag_mae": grad_mag_mae,
        "grad_mag_rmse": grad_mag_rmse,
        "flame_front_rmse": front_rmse,
        "flame_front_grad_mae": front_grad_mae,
    }


def compute_radial_spectra(
    pred: np.ndarray,
    gt: np.ndarray,
    *,
    n_bins: int = 32,
    band_edges: Tuple[float, float] = (BAND_LOW_MAX, BAND_MID_MAX),
) -> Dict[str, Any]:
    """Compute exact 2D Parseval band errors, HF retention, and isotropic radial spectra.

    Uses orthonormal full 2D FFT (``norm="ortho"``) so that:
      ``band_mse_dc + band_mse_low + band_mse_mid + band_mse_high == spatial_mse``
    holds up to floating-point precision (~1e-12).
    """
    p = _as_batch_3d(pred, "pred")
    g = _as_batch_3d(gt, "gt")
    if p.shape != g.shape:
        raise ValueError(f"pred shape {p.shape} != gt shape {g.shape}")

    n, h, w = g.shape
    low_max, mid_max = float(band_edges[0]), float(band_edges[1])
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    kr = np.sqrt(fy * fy + fx * fx)

    mask_dc = kr == 0.0
    mask_low = (kr > 0.0) & (kr <= low_max)
    mask_mid = (kr > low_max) & (kr <= mid_max)
    mask_high = kr > mid_max
    mask_hf_compat = kr >= mid_max

    diff = p - g
    spatial_mse = np.mean(diff ** 2, axis=(1, 2))
    spec_err = np.abs(np.fft.fft2(diff, norm="ortho")) ** 2 / float(h * w)

    band_mse_dc = np.sum(spec_err[:, mask_dc], axis=1)
    band_mse_low = np.sum(spec_err[:, mask_low], axis=1)
    band_mse_mid = np.sum(spec_err[:, mask_mid], axis=1)
    band_mse_high = np.sum(spec_err[:, mask_high], axis=1)

    safe_mse = np.maximum(spatial_mse, 1e-18)
    band_share_low = 100.0 * band_mse_low / safe_mse
    band_share_mid = 100.0 * band_mse_mid / safe_mse
    band_share_high = 100.0 * band_mse_high / safe_mse

    # Zero-mean field power spectra for HF energy ratio and HF power retention
    p_zm = p - p.mean(axis=(1, 2), keepdims=True)
    g_zm = g - g.mean(axis=(1, 2), keepdims=True)
    spec_p = np.abs(np.fft.fft2(p_zm, norm="ortho")) ** 2 / float(h * w)
    spec_g = np.abs(np.fft.fft2(g_zm, norm="ortho")) ** 2 / float(h * w)

    tot_p = np.maximum(np.sum(spec_p, axis=(1, 2)), 1e-18)
    tot_g = np.maximum(np.sum(spec_g, axis=(1, 2)), 1e-18)
    hf_p = np.sum(spec_p[:, mask_hf_compat], axis=1)
    hf_g = np.sum(spec_g[:, mask_hf_compat], axis=1)

    hf_pct_pred = 100.0 * hf_p / tot_p
    hf_pct_gt = 100.0 * hf_g / tot_g
    hf_power_retention = hf_p / np.maximum(hf_g, 1e-18)

    # Radial binning up to Nyquist (0.5 cycles/pixel) on log-spaced or linear-spaced bins
    k_max = 0.5
    bin_edges = np.linspace(0.0, k_max, int(n_bins) + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    e_gt_bins = np.zeros((n, int(n_bins)), dtype=np.float64)
    e_pred_bins = np.zeros((n, int(n_bins)), dtype=np.float64)
    e_err_bins = np.zeros((n, int(n_bins)), dtype=np.float64)
    valid_bins = np.zeros(int(n_bins), dtype=bool)

    for b in range(int(n_bins)):
        if b == 0:
            bmask = (kr > 0.0) & (kr <= bin_edges[b + 1])
        else:
            bmask = (kr > bin_edges[b]) & (kr <= bin_edges[b + 1])
        cnt = int(bmask.sum())
        if cnt > 0:
            valid_bins[b] = True
            # Radial shell mean power density * shell count or mean PSD per mode
            e_gt_bins[:, b] = np.mean(spec_g[:, bmask], axis=1)
            e_pred_bins[:, b] = np.mean(spec_p[:, bmask], axis=1)
            e_err_bins[:, b] = np.mean(spec_err[:, bmask], axis=1)

    k_c = bin_centers[valid_bins]
    e_gt_mean = e_gt_bins[:, valid_bins].mean(axis=0)
    e_pred_mean = e_pred_bins[:, valid_bins].mean(axis=0)
    e_err_mean = e_err_bins[:, valid_bins].mean(axis=0)
    e_ratio_mean = e_pred_mean / np.maximum(e_gt_mean, 1e-18)

    return {
        "per_frame": {
            "spatial_mse": spatial_mse,
            "band_mse_dc": band_mse_dc,
            "band_mse_low": band_mse_low,
            "band_mse_mid": band_mse_mid,
            "band_mse_high": band_mse_high,
            "band_rmse_low": np.sqrt(np.maximum(band_mse_low, 0.0)),
            "band_rmse_mid": np.sqrt(np.maximum(band_mse_mid, 0.0)),
            "band_rmse_high": np.sqrt(np.maximum(band_mse_high, 0.0)),
            "band_mse_share_low_pct": band_share_low,
            "band_mse_share_mid_pct": band_share_mid,
            "band_mse_share_high_pct": band_share_high,
            "hf_pct_pred": hf_pct_pred,
            "hf_pct_gt": hf_pct_gt,
            "hf_power_retention": hf_power_retention,
            "hf_power_retention_pct": 100.0 * hf_power_retention,
        },
        "radial_curves": {
            "k_centers": k_c.tolist(),
            "e_gt": e_gt_mean.tolist(),
            "e_pred": e_pred_mean.tolist(),
            "e_err": e_err_mean.tolist(),
            "e_ratio": e_ratio_mean.tolist(),
            "band_edges": [low_max, mid_max, k_max],
        },
    }


def _find_dps_pack_dir() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    candidates = [here / "dps_pack", here.parent / "dps_pack"]
    for cand in candidates:
        if (cand / "fourier_eval_plus" / "__init__.py").is_file():
            return cand
    return None


def compute_fourier_eval_plus(
    gt: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    *,
    groups: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Run ``dps_pack/fourier_eval_plus`` (paper27 directional NRMSE & Parseval amp/phase).

    Returns a compact summary dict keyed by method label, or ``None`` if unavailable.
    """
    dps_pack_dir = _find_dps_pack_dir()
    if dps_pack_dir is None:
        warnings.warn("dps_pack/fourier_eval_plus not found; skipping directional spectral evaluation.")
        return None
    if str(dps_pack_dir) not in sys.path:
        sys.path.insert(0, str(dps_pack_dir))

    from fourier_eval_plus import evaluate as fep_evaluate

    gt_3d = _as_batch_3d(gt, "gt")
    pred_3d = {k: _as_batch_3d(v, k) for k, v in predictions.items()}
    res = fep_evaluate(gt_3d, pred_3d, enhancements=("paper27", "parseval"), groups=list(groups) if groups else None)

    p27_sum = res.enhancements["paper27"]["summary"]
    prs_sum = res.enhancements["parseval"]["summary"]
    base_sum = res.baseline.summary["methods"]

    out: Dict[str, Any] = {}
    for label in pred_3d:
        p27_joint = p27_sum[label]["joint"]
        ax0 = prs_sum[label]["axes"]["axis0"]
        ax1 = prs_sum[label]["axes"]["axis1"]

        def _band_split(axis_dict: Mapping[str, Any]) -> Dict[str, Any]:
            tot_mse = float(axis_dict["total"]["error_mse"]["mean"])
            tot_mag = float(axis_dict["total"]["magnitude_mse"]["mean"])
            tot_pha = float(axis_dict["total"]["phase_mse"]["mean"])
            bands_out: Dict[str, Any] = {}
            for bname in ("dc", "low", "mid", "high"):
                b = axis_dict["bands"][bname]
                bands_out[bname] = {
                    "error_mse": float(b["error_mse"]["mean"]),
                    "rmse": float(b["rmse"]["mean"]),
                    "magnitude_mse": float(b["magnitude_mse"]["mean"]),
                    "phase_mse": float(b["phase_mse"]["mean"]),
                    "fraction_of_total_mse": float(b["fraction_of_total_mse"]["mean"]),
                }
            return {
                "total_mse": tot_mse,
                "magnitude_mse": tot_mag,
                "phase_mse": tot_pha,
                "magnitude_share_pct": 100.0 * tot_mag / max(tot_mse, 1e-18),
                "phase_share_pct": 100.0 * tot_pha / max(tot_mse, 1e-18),
                "bands": bands_out,
            }

        out[label] = {
            "directional_psd": {
                "D_overall": float(base_sum[label]["overall"]["D_overall"]["mean"]),
                "D_log_overall": float(base_sum[label]["overall"]["D_log_overall"]["mean"]),
            },
            "paper27_nrmse_sp": {
                k: (float(v["NRMSE_sp"]["mean"]) if v["NRMSE_sp"]["mean"] is not None else None)
                for k, v in p27_joint.items()
            },
            "parseval_axis0": _band_split(ax0),
            "parseval_axis1": _band_split(ax1),
        }
    return out


def _ms(vals: Sequence[float] | np.ndarray) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def summarize_field_metrics(
    pred_mean: np.ndarray,
    gt: np.ndarray,
    *,
    pred_d1: Optional[np.ndarray] = None,
    cases: Optional[Sequence[str]] = None,
    train_range: Optional[Tuple[float, float]] = None,
    iou_thresh: Optional[float] = 1200.0,
    seconds_per_draw_frame: float = 0.0,
    region_mask: Optional[np.ndarray] = None,
    pred_std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Summarize pointwise, structural, gradient, flame-front, and spectral metrics (mean +/- std).

    Args:
        pred_mean: ``(N, H, W)`` ensemble mean (or single deterministic prediction).
        gt: ``(N, H, W)`` ground truth in physical units.
        pred_d1: optional ``(N, H, W)`` single stochastic draw; defaults to ``pred_mean``.
        cases: optional length-N list of case names for ``per_case_rmse_mean``.
        train_range: ``(lo, hi)`` used to normalize fields to ``[0, 1]`` for SSIM.
            If omitted, falls back to ``(gt.min(), gt.max())``.
        iou_thresh: threshold for binary high-value IoU (e.g. ``1200.0`` K for temperature);
            set ``None`` to omit IoU for non-temperature fields.
        seconds_per_draw_frame: runtime per draw per frame in seconds.
        region_mask: optional boolean ``(N, H, W)`` mask for localized RMSE/MAE/NMAE
            (e.g., unobserved/hole region in inpainting); full-field metrics are always reported
            and ``region_*`` metrics are included when ``region_mask`` is supplied.
        pred_std: optional ``(N, H, W)`` per-pixel std across stochastic draws.
    """
    pm = _as_batch_3d(pred_mean, "pred_mean")
    g = _as_batch_3d(gt, "gt")
    p1 = _as_batch_3d(pred_d1, "pred_d1") if pred_d1 is not None else pm
    if pm.shape != g.shape or p1.shape != g.shape:
        raise ValueError("pred_mean, pred_d1, and gt must share shape (N, H, W)")

    n, h, w = g.shape
    if train_range is None:
        lo, hi = float(g.min()), float(g.max())
    else:
        lo, hi = float(train_range[0]), float(train_range[1])
    span = max(hi - lo, 1e-12)
    ssim_region = torch.ones((1, 1, h, w), dtype=torch.bool)

    rmses, maes, nmaes, ssims, ious = [], [], [], [], []
    reg_rmses, reg_maes, reg_nmaes = [], [], []
    by_case: Dict[str, List[float]] = {}

    for i in range(n):
        diff = pm[i] - g[i]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mae = float(np.mean(np.abs(diff)))
        nm = nmae_pct(pm[i], g[i])

        p_n = torch.from_numpy(((pm[i] - lo) / span).astype(np.float32))[None, None]
        g_n = torch.from_numpy(((g[i] - lo) / span).astype(np.float32))[None, None]
        ssim = float(_ssim(p_n, g_n, ssim_region))

        rmses.append(rmse)
        maes.append(mae)
        nmaes.append(nm)
        ssims.append(ssim)
        if iou_thresh is not None:
            ious.append(threshold_iou(pm[i], g[i], float(iou_thresh)))
        if cases is not None:
            by_case.setdefault(str(cases[i]), []).append(rmse)

        if region_mask is not None:
            rmask = np.asarray(region_mask[i], dtype=bool)
            if np.any(rmask):
                rdiff = diff[rmask]
                reg_rmses.append(float(np.sqrt(np.mean(rdiff ** 2))))
                reg_maes.append(float(np.mean(np.abs(rdiff))))
                reg_nmaes.append(nmae_pct(pm[i][rmask], g[i][rmask]))

    grad_mean = compute_gradient_metrics(pm, g)
    grad_d1 = compute_gradient_metrics(p1, g)
    spec_mean = compute_radial_spectra(pm, g)
    spec_d1 = compute_radial_spectra(p1, g)

    pf_m = spec_mean["per_frame"]
    pf_1 = spec_d1["per_frame"]

    out: Dict[str, Any] = {
        "n_samples": n,
        "seconds_per_draw_frame": float(seconds_per_draw_frame),
        "rmse_k": _ms(rmses),
        "mae_k": _ms(maes),
        "nmae_pct": _ms(nmaes),
        "ssim": _ms(ssims),
        "grad_mae_k": _ms(grad_mean["grad_mae"]),
        "grad_mag_mae_k": _ms(grad_mean["grad_mag_mae"]),
        "grad_mag_rmse_k": _ms(grad_mean["grad_mag_rmse"]),
        "flame_front_rmse_k": _ms(grad_mean["flame_front_rmse"]),
        "flame_front_grad_mae_k": _ms(grad_mean["flame_front_grad_mae"]),
        "grad_mae_d1_k": _ms(grad_d1["grad_mae"]),
        "flame_front_grad_mae_d1_k": _ms(grad_d1["flame_front_grad_mae"]),
        "hf_pct_d1": _ms(pf_1["hf_pct_pred"]),
        "hf_pct_mean": _ms(pf_m["hf_pct_pred"]),
        "hf_pct_gt": _ms(pf_m["hf_pct_gt"]),
        "hf_power_retention_d1": _ms(pf_1["hf_power_retention"]),
        "hf_power_retention_mean": _ms(pf_m["hf_power_retention"]),
        "hf_power_retention_d1_pct": _ms(pf_1["hf_power_retention_pct"]),
        "hf_power_retention_mean_pct": _ms(pf_m["hf_power_retention_pct"]),
        "band_rmse_low_k": _ms(pf_m["band_rmse_low"]),
        "band_rmse_mid_k": _ms(pf_m["band_rmse_mid"]),
        "band_rmse_high_k": _ms(pf_m["band_rmse_high"]),
        "band_mse_share_low_pct": _ms(pf_m["band_mse_share_low_pct"]),
        "band_mse_share_mid_pct": _ms(pf_m["band_mse_share_mid_pct"]),
        "band_mse_share_high_pct": _ms(pf_m["band_mse_share_high_pct"]),
        "band_rmse_high_d1_k": _ms(pf_1["band_rmse_high"]),
    }

    if iou_thresh is not None:
        out["iou_1200k"] = _ms(ious)
    if cases is not None:
        out["per_case_rmse_mean"] = {c: float(np.mean(v)) for c, v in sorted(by_case.items())}
    if reg_rmses:
        out["region_rmse_k"] = _ms(reg_rmses)
        out["region_mae_k"] = _ms(reg_maes)
        out["region_nmae_pct"] = _ms(reg_nmaes)
    if pred_std is not None:
        std_arr = _as_batch_3d(pred_std, "pred_std")
        out["uncertainty_std_mean"] = _ms(np.mean(std_arr, axis=(1, 2)))
        if region_mask is not None:
            rmask_all = np.asarray(region_mask, dtype=bool)
            out["uncertainty_std_region"] = _ms(
                [float(np.mean(std_arr[i][rmask_all[i]])) for i in range(n) if np.any(rmask_all[i])]
            )
    return out


__all__ = [
    "BAND_LOW_MAX",
    "BAND_MID_MAX",
    "compute_fourier_eval_plus",
    "compute_gradient_metrics",
    "compute_radial_spectra",
    "hf_pct_2d",
    "nmae_pct",
    "summarize_field_metrics",
    "threshold_iou",
]
