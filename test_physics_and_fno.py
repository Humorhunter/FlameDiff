"""Unit and smoke tests for physics_eval, extended SpatialObservation/baselines, and FNO2d."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from model.FNO2d import FNO2d, SpatialFNO
from physics_eval import (
    compute_fourier_eval_plus,
    compute_gradient_metrics,
    compute_radial_spectra,
    summarize_field_metrics,
)
from spatial_baselines import SpatialUNet, idw_interpolate, inpaint_nearest_fill, interpolate, voronoi_interpolate
from spatial_mmps_observation import DEFAULT_SENSOR_COORDS_XY, SpatialObservation


def test_parseval_band_exactness_and_hf_retention() -> None:
    rng = np.random.default_rng(42)
    h, w = 192, 256
    yy, xx = np.mgrid[0:h, 0:w]
    gt = (
        800.0
        + 300.0 * np.sin(2.0 * np.pi * yy / 48.0) * np.cos(2.0 * np.pi * xx / 64.0)
        + 60.0 * np.sin(2.0 * np.pi * yy / 5.0)
        + 15.0 * rng.standard_normal((h, w))
    )
    # Smoothed prediction damps HF
    pred = 805.0 + 290.0 * np.sin(2.0 * np.pi * yy / 48.0) * np.cos(2.0 * np.pi * xx / 64.0)

    res = compute_radial_spectra(pred[None], gt[None])
    pf = res["per_frame"]
    band_sum = (
        pf["band_mse_dc"][0]
        + pf["band_mse_low"][0]
        + pf["band_mse_mid"][0]
        + pf["band_mse_high"][0]
    )
    assert np.isclose(band_sum, pf["spatial_mse"][0], rtol=1e-10, atol=1e-10)
    assert pf["hf_power_retention"][0] < 0.2

    id_res = compute_radial_spectra(gt[None], gt[None])["per_frame"]
    assert np.isclose(id_res["hf_power_retention"][0], 1.0, atol=1e-10)


def test_gradient_metrics_analytical() -> None:
    h, w = 32, 48
    yy, xx = np.mgrid[0:h, 0:w]
    gt = 300.0 + 4.0 * yy + 3.0 * xx
    pred = 300.0 + 6.0 * yy + 3.0 * xx  # dy differs by 2.0, dx differs by 0.0 -> grad_mae = 1.0
    gm = compute_gradient_metrics(pred[None], gt[None])
    assert np.isclose(gm["grad_mae"][0], 1.0, atol=1e-10)
    assert np.isclose(gm["grad_mag_mae"][0], np.hypot(6.0, 3.0) - np.hypot(4.0, 3.0), atol=1e-10)

    summary = summarize_field_metrics(pred[None], gt[None], cases=["T1030"], train_range=(300.0, 600.0))
    assert "grad_mae_k" in summary
    assert "band_rmse_low_k" in summary
    assert "hf_power_retention_d1_pct" in summary


def test_fourier_eval_plus_bridge() -> None:
    rng = np.random.default_rng(7)
    gt = rng.normal(1000.0, 100.0, size=(2, 32, 48))
    pred = gt + rng.normal(0.0, 10.0, size=(2, 32, 48))
    res = compute_fourier_eval_plus(gt, {"m1": pred}, groups=["T1030", "T1040"])
    assert res is not None
    assert "m1" in res
    p0 = res["m1"]["parseval_axis0"]
    assert np.isclose(p0["magnitude_mse"] + p0["phase_mse"], p0["total_mse"], rtol=1e-8)


def test_extended_observation_operators_adjoint_and_project() -> None:
    # Backward compatibility: default sensors still enforces 8 points
    with pytest.raises(ValueError):
        SpatialObservation("sensors", sensor_coords_xy=DEFAULT_SENSOR_COORDS_XY[:7])

    ops = [
        SpatialObservation.from_random_sensors(num_sensors=49, seed=1),
        SpatialObservation.from_random_sensors(sparsity=0.015, seed=2),
        SpatialObservation.from_random_inpaint(box_hw=(48, 64), num_boxes=2, seed=3),
        SpatialObservation.from_stripe_inpaint(orientation="vertical", width=24, num_stripes=2, seed=4),
        SpatialObservation("inpaint", hole_bounds=(20, 80, 30, 110)),
    ]
    g = torch.Generator().manual_seed(0)
    for op in ops:
        x = torch.randn((2, 1, 192, 256), generator=g)
        y = torch.randn((2, *op.shape), generator=g)
        lhs = (op.measure(x) * y).sum().item()
        rhs = (x * op.adjoint(y)).sum().item()
        assert np.isclose(lhs, rhs, rtol=1e-4, atol=1e-4)

        obs = op.measure(x)
        proj = op.project(torch.randn_like(x), obs)
        assert torch.allclose(op.measure(proj), obs, atol=1e-5)


def test_voronoi_idw_nearest_and_unet_sensors() -> None:
    op = SpatialObservation.from_random_sensors(num_sensors=49, seed=11)
    x = torch.randn((2, 1, 192, 256))
    obs = op.measure(x)
    vor = voronoi_interpolate(obs, op.sensor_coords_xy)
    idw = idw_interpolate(obs, op.sensor_coords_xy)
    assert vor.shape == x.shape
    assert idw.shape == x.shape
    assert torch.allclose(op.measure(vor), obs, atol=1e-5)
    assert torch.allclose(op.measure(idw), obs, atol=1e-5)

    unet_s = SpatialUNet("sensors", base_channels=8)
    out = unet_s(obs, op)
    assert out.shape == x.shape
    out.sum().backward()

    stripe_op = SpatialObservation.from_stripe_inpaint(seed=5)
    obs_s = stripe_op.measure(x)
    filled = inpaint_nearest_fill(obs_s, stripe_op.observation_mask(obs_s))
    assert filled.shape == x.shape
    assert torch.allclose(stripe_op.measure(filled), obs_s, atol=1e-5)
    assert torch.allclose(interpolate(obs_s, stripe_op, "nearest"), filled, atol=1e-5)


def test_fno2d_and_spatial_fno_multiscale_and_sensors() -> None:
    fno = FNO2d(in_channels=1, out_channels=1, modes1=12, modes2=12, width=16, n_layers=2, padding=4)
    x = torch.randn((2, 1, 192, 256), requires_grad=True)
    y = fno(x)
    assert y.shape == x.shape
    y.mean().backward()

    sf_sr = SpatialFNO("sr", modes1=12, modes2=12, width=16, n_layers=2, padding=4)
    for sc in (2, 4, 8, 16):
        op = SpatialObservation("sr", sr_scale=sc)
        obs = op.measure(x.detach())
        out = sf_sr(obs, op)
        assert out.shape == (2, 1, 192, 256)

    op_sens = SpatialObservation.from_random_sensors(num_sensors=32, seed=9)
    sf_sens = SpatialFNO("sensors", modes1=12, modes2=12, width=16, n_layers=2, padding=4)
    obs_sens = op_sens.measure(x.detach())
    out_sens = sf_sens(obs_sens, op_sens)
    assert out_sens.shape == (2, 1, 192, 256)
    out_sens.mean().backward()


def test_cli_smoke_multitask_and_fno_sr() -> None:
    repo_dir = Path(__file__).resolve().parent
    data_root = next(
        (
            cand
            for cand in (
                repo_dir.parent / "H2_Tco_jet_flames_3fields" / "9cases_slice_5_200_192_256",
                repo_dir.parent.parent / "H2_Tco_jet_flames_3fields" / "9cases_slice_5_200_192_256",
            )
            if cand.is_dir()
        ),
        None,
    )
    if data_root is None:
        pytest.skip("Dataset not present locally")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        subprocess.run(
            [
                sys.executable,
                "eval_multitask_panel.py",
                "--data-root",
                str(data_root),
                "--panel",
                "test9",
                "--max-samples",
                "2",
                "--tasks",
                "sr_4x,sensors_rand49,inpaint_rand48,inpaint_stripe",
                "--device",
                "cpu",
                "--out-dir",
                str(td_path / "mt_out"),
            ],
            cwd=repo_dir,
            check=True,
        )
        assert (td_path / "mt_out" / "results.json").is_file()
        assert (td_path / "mt_out" / "summary.md").is_file()

        subprocess.run(
            [
                sys.executable,
                "train_eval_sr_fno.py",
                "--data-root",
                str(data_root),
                "--mode",
                "sr",
                "--scales",
                "4,8",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--modes",
                "8",
                "--width",
                "16",
                "--n-layers",
                "2",
                "--max-train",
                "4",
                "--max-val",
                "2",
                "--panel",
                "test9",
                "--max-samples",
                "2",
                "--device",
                "cpu",
                "--out-dir",
                str(td_path / "fno_out"),
            ],
            cwd=repo_dir,
            check=True,
        )
        assert (td_path / "fno_out" / "fno_sr_4x.pt").is_file()
        assert (td_path / "fno_out" / "results.json").is_file()

        subprocess.run(
            [
                sys.executable,
                "train_eval_sr_fno.py",
                "--data-root",
                str(data_root),
                "--mode",
                "sensors",
                "--n-layouts",
                "2",
                "--epochs",
                "1",
                "--batch-size",
                "2",
                "--modes",
                "8",
                "--width",
                "16",
                "--n-layers",
                "2",
                "--max-train",
                "4",
                "--max-val",
                "2",
                "--panel",
                "test9",
                "--max-samples",
                "2",
                "--device",
                "cpu",
                "--out-dir",
                str(td_path / "fno_sens_out"),
            ],
            cwd=repo_dir,
            check=True,
        )
        assert (td_path / "fno_sens_out" / "fno_sensors.pt").is_file()
        assert (td_path / "fno_sens_out" / "results.json").is_file()
