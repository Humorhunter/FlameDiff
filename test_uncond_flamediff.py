"""End-to-end tests for canonical unconditional FlameDiff (AE -> Unconditional Prior -> Adap-DPS)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from dataset import FlameDiffDataset, compute_train_stats
from spatial_mmps_observation import SpatialObservation
from training.EnDecoderAgent import AutoEncoderAgent
from training.FlameAgent import FlameAgent
from training.config_utils import load_config


def _make_tiny_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "9cases_slice_5_200_192_256"
    rng = np.random.default_rng(42)
    for case in ("T1030", "T1050"):
        sdir = root / case / "grade_192_256_npdata_0"
        sdir.mkdir(parents=True, exist_ok=True)
        for fn, lo, hi in (("T", 300.0, 1600.0), ("OH", 0.0, 0.004), ("HO2", 0.0, 0.0002)):
            arr = rng.uniform(lo, hi, size=(200, 192, 256)).astype(np.float32)
            np.save(sdir / f"{fn}.npy", arr)
    return root


def test_config_load_and_overrides(tmp_path: Path):
    cfg = load_config(
        Path(__file__).parent / "config" / "default_training.yaml",
        overrides=[
            "exp_name=test_run",
            "data.fields=T,OH,HO2",
            "diffusion.prior_arch=unet",
            "autoencoder.arch=mscae",
            "autoencoder.latent_channels=3",
        ],
    )
    assert cfg["exp_name"] == "test_run"
    assert cfg["log_dir"] == "./outputs/test_run"
    assert cfg["data"]["fields"] == ["T", "OH", "HO2"]
    assert cfg["diffusion"]["prior_arch"] == "unet"
    assert cfg["autoencoder"]["arch"] == "mscae"
    assert cfg["autoencoder"]["latent_channels"] == 3


def test_dataset_strict_temporal_split_and_no_leakage(tmp_path: Path):
    root = _make_tiny_dataset(tmp_path)
    ranges, stats = compute_train_stats(root, fields=("T", "OH"), train_frames=(0, 130))
    assert set(ranges) == {"T", "OH"}
    assert stats["T"]["norm_std"] > 0.0

    tr = FlameDiffDataset(root, fields=("T", "OH"), split="train", field_ranges=ranges)
    va = FlameDiffDataset(root, fields=("T", "OH"), split="val", field_ranges=ranges)
    te = FlameDiffDataset(root, fields=("T", "OH"), split="test", field_ranges=ranges)
    assert len(tr) == 2 * 130
    assert len(va) == 2 * 20
    assert len(te) == 2 * 30
    assert tr[0].shape == (2, 192, 256)
    tr_frames = {tr.sample_meta(i)["frame"] for i in range(len(tr))}
    va_frames = {va.sample_meta(i)["frame"] for i in range(len(va))}
    te_frames = {te.sample_meta(i)["frame"] for i in range(len(te))}
    assert tr_frames.isdisjoint(va_frames)
    assert tr_frames.isdisjoint(te_frames)
    assert va_frames.isdisjoint(te_frames)


@pytest.mark.parametrize("ae_arch,prior_arch,fields", [
    ("legacy", "vit", ("T",)),
    ("mscae", "unet", ("T", "OH", "HO2")),
    ("mslatent3", "vit", ("T",)),
])
def test_ae_prior_and_adap_dps_end_to_end(tmp_path: Path, ae_arch: str, prior_arch: str, fields: tuple[str, ...]):
    c_in = len(fields)
    ranges = {fn: [0.0, 100.0] for fn in fields}
    stats = {fn: {"norm_std": 0.2} for fn in fields}
    ae_cfg = {
        "arch": ae_arch,
        "in_channels": c_in,
        "latent_channels": c_in,
        "latent_activation": "linear",
        "output_activation": "linear",
    }
    ae_agent = AutoEncoderAgent(ae_config=ae_cfg, fields=fields, field_ranges=ranges, channel_stats=stats)
    x = torch.rand(2, c_in, 192, 256)
    losses = ae_agent.compute_loss(x)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    ae_ckpt_path = tmp_path / f"ae_{ae_arch}.pt"
    ae_agent.save_checkpoint(ae_ckpt_path, epoch=1, val_loss=float(losses["mse"].item()))
    ae_reloaded, ae_meta = AutoEncoderAgent.from_checkpoint(ae_ckpt_path)
    assert torch.allclose(ae_agent.eval()(x), ae_reloaded.eval()(x), atol=1e-6)

    prior_cfg = {
        "prior_arch": prior_arch,
        "d_model": 64,
        "num_heads": 4,
        "num_layers": 2,
        "unet_base_channels": 16,
    }
    flame = FlameAgent(
        ae_config=ae_meta["ae_config"],
        ae_weights=ae_meta["weights"],
        prior_config=prior_cfg,
        fields=fields,
        field_ranges=ranges,
        channel_stats=stats,
    )
    expected_latent = c_in * 3 if ae_arch == "mslatent3" else c_in
    if ae_arch == "mslatent3":
        z1, z2, z3 = ae_agent.model.encode_levels(x)
        assert tuple(z1.shape) == (2, c_in, 12, 16)
        assert tuple(z2.shape) == (2, c_in, 24, 32)
        assert tuple(z3.shape) == (2, c_in, 48, 64)

    with torch.no_grad():
        raw_z = flame.autoendecoder.encoder(x)
    assert raw_z.shape[1] == expected_latent
    mean_v, std_v = flame.fit_latent_scale(raw_z)
    assert len(mean_v) == expected_latent and all(s > 0 for s in std_v)
    z_std = flame.standardize_latent(raw_z)
    assert abs(float(z_std.mean())) < 1e-4

    loss_diff = flame.training_loss_from_latent(z_std)
    assert torch.isfinite(loss_diff)
    loss_diff.backward()
    flame.update_ema()

    prior_ckpt_path = tmp_path / f"prior_{prior_arch}.pt"
    flame.save_checkpoint(prior_ckpt_path, epoch=1, global_step=1, val_loss=float(loss_diff.item()))
    reloaded, _ = FlameAgent.from_checkpoint(prior_ckpt_path)

    # Unconditional sampling
    uncond = reloaded.sample_unconditional(batch_size=1, steps=3, seed=0)
    assert uncond.shape == (1, c_in, 192, 256)
    assert torch.isfinite(uncond).all()

    # Adap-DPS across SR (2x & 16x), sensors, and inpaint
    for task, sc in (("sr", 2), ("sr", 16), ("sensors", 4), ("inpaint", 4)):
        op = SpatialObservation(task, num_channels=c_in, observed_channels=tuple(range(c_in)), sr_scale=sc)
        obs = op.measure(x[:1])
        raw, proj = reloaded.sample_adap_dps(
            obs, op.measure, project_fn=op.project, steps=3, dps_weight=0.30, guidance_max_timestep=950, seed=0
        )
        assert raw.shape == (1, c_in, 192, 256) and torch.isfinite(raw).all()
        assert proj.shape == (1, c_in, 192, 256) and torch.isfinite(proj).all()
        meas_err = float((op.measure(proj) - obs).abs().max().item())
        assert meas_err < 1e-5, f"{task}({sc}x) projection error too large: {meas_err}"
