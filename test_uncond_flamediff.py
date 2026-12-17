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

    torch.randn(31)  # unrelated global RNG use must not change a seeded trajectory
    torch.testing.assert_close(uncond, reloaded.sample_unconditional(batch_size=1, steps=3, seed=0))

    # Adap-DPS across SR (2x & 16x), sensors, and inpaint
    for task, sc in (("sr", 2), ("sr", 16), ("sensors", 4), ("inpaint", 4)):
        op = SpatialObservation(task, num_channels=c_in, observed_channels=tuple(range(c_in)), sr_scale=sc)
        obs = op.measure(x[:1])
        raw, proj = reloaded.sample_adap_dps(
            obs, op.measure, project_fn=op.project, steps=3, dps_weight=0.30, guidance_max_timestep=950, seed=0
        )
        assert raw.shape == (1, c_in, 192, 256) and torch.isfinite(raw).all()
        assert proj.shape == (1, c_in, 192, 256) and torch.isfinite(proj).all()
        if task == "sr" and sc == 2:
            torch.randn(31)
            replay, _ = reloaded.sample_adap_dps(obs, op.measure, steps=3, seed=0, dps_weight=0.30, guidance_max_timestep=950)
            torch.testing.assert_close(raw, replay)
        meas_err = float((op.measure(proj) - obs).abs().max().item())
        assert meas_err < 1e-5, f"{task}({sc}x) projection error too large: {meas_err}"


def test_mslatent3_dense_gradients_arbitrary_size_and_collapse_guard():
    from model.EnDeCoder import build_autoencoder

    ae_cfg = {
        "arch": "mslatent3",
        "in_channels": 1,
        "latent_channels": 1,
        "base_channels": 16,
        "latent_activation": "linear",
        "output_activation": "linear",
    }
    model = build_autoencoder(ae_cfg)

    # 1. No GroupNorm(1, 1) bottlenecks anywhere in mslatent3
    for mod in model.modules():
        if isinstance(mod, torch.nn.GroupNorm):
            assert mod.num_channels > 1, f"Found single-channel GroupNorm: {mod}"

    # 2. Exact roundtrip + dense (0% dead-zero) gradients on all 3 joint channels
    z = torch.randn(2, 3, 48, 64, requires_grad=True)
    x_hat = model.decoder(z)
    (grad,) = torch.autograd.grad(x_hat.square().sum(), z)
    for c in range(3):
        zero_frac = float((grad[:, c] == 0).float().mean().item())
        assert zero_frac == 0.0, f"Channel {c} has {zero_frac*100:.2f}% zero gradients"

    # 3. Non-192x256 input support (no hardcoded (12, 16)/(24, 32) shapes)
    x_small = torch.randn(2, 1, 64, 64)
    z1, z2, z3 = model.encode_levels(x_small)
    assert (z1.shape, z2.shape, z3.shape) == ((2, 1, 4, 4), (2, 1, 8, 8), (2, 1, 16, 16))
    z_joint = model.encoder.join_levels(z1, z2, z3)
    s1, s2, s3 = model.decoder.split_latent(z_joint)
    assert torch.allclose(s1, z1, atol=1e-6)
    assert torch.allclose(s2, z2, atol=1e-6)
    assert torch.allclose(s3, z3, atol=1e-6)
    assert model.decoder(z_joint).shape == (2, 1, 64, 64)

    # 4. Native-level latent_reg & latent_tv_loss work cleanly
    ae_agent = AutoEncoderAgent(
        ae_config=ae_cfg, fields=("T",), latent_reg_weight=1e-4, latent_tv_weight=1e-4
    )
    losses = ae_agent.compute_loss(x_small)
    assert torch.isfinite(losses["loss"])

    # 5. Collapsed latent channel guard raises RuntimeError in fit_latent_scale
    flame = FlameAgent(
        ae_config=ae_cfg,
        prior_config={"prior_arch": "vit", "d_model": 32, "num_heads": 4, "num_layers": 1},
        fields=("T",),
    )
    collapsed = torch.randn(4, 3, 48, 64)
    collapsed[:, 0] = 0.0
    with pytest.raises(RuntimeError, match="collapsed"):
        flame.fit_latent_scale(collapsed, min_std_check=1e-2)
