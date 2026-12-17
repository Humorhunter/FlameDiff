"""Regression tests for paired observations and trustworthy benchmark resumption."""

import hashlib

import numpy as np
import pytest
import torch

import eval_multitask_panel as panel


class RecordingAgent:
    field_ranges = {"T": (0.0, 1000.0)}

    def __init__(self):
        self.observations = []

    def sample_adap_dps(self, obs, measure_fn, **kwargs):
        self.observations.append(obs.detach().clone())
        return torch.zeros((len(obs), 1, 192, 256), device=obs.device), None

    def denormalize(self, field):
        return field


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.observations = []

    def forward(self, obs, op):
        self.observations.append(obs.detach().clone())
        return torch.zeros((len(obs), 1, 192, 256), device=obs.device)


def _fixture_data():
    rng = np.random.default_rng(22)
    return rng.uniform(200, 900, size=(5, 192, 256)).astype(np.float32)


def _run_dps(token, batch_size, draws=1):
    gt = _fixture_data()
    spec = panel.parse_task_token(token)
    ops = panel._build_ops_for_task(spec, len(gt), shared_mask=False, seed=19)
    agent = RecordingAgent()
    metrics, *_ = panel._eval_adap_dps_task(
        agent, spec, ops, gt, ["case"] * len(gt), (0.0, 1000.0), 0.15,
        batch_size=batch_size, steps=2, draws=draws, dps_weight=0.3,
        gmax=1, seed=19, use_bf16=False, device=torch.device("cpu"),
    )
    return agent.observations, metrics


@pytest.mark.parametrize("token", ["sensors_fixed8_noise30", "sensors_rand7_noise30"])
def test_noise_matches_across_batch_sizes_and_deterministic_model(monkeypatch, token):
    monkeypatch.setattr(panel, "summarize_field_metrics", lambda *args, **kwargs: {})
    observations = []
    for batch_size in (1, 2, 4):
        chunks, _ = _run_dps(token, batch_size)
        observations.append(torch.cat(chunks, dim=0))

    gt = _fixture_data()
    spec = panel.parse_task_token(token)
    ops = panel._build_ops_for_task(spec, len(gt), shared_mask=False, seed=19)
    model = RecordingModel()
    panel._eval_deterministic_model(
        model, spec, ops, gt, ["case"] * len(gt), (0.0, 1000.0), 0.15,
        batch_size=3, seed=19, device=torch.device("cpu"),
    )
    reference = torch.cat(model.observations, dim=0)
    classical_observations = []

    def record_interpolation(obs, op, method):
        classical_observations.append(obs.detach().clone())
        return torch.zeros((len(obs), 1, 192, 256), device=obs.device)

    monkeypatch.setattr(panel, "interpolate", record_interpolation)
    panel._eval_classical(
        spec, ops, gt, ["case"] * len(gt), (0.0, 1000.0), 0.15, 19,
        torch.device("cpu"),
    )
    for start in range(0, len(classical_observations), len(gt)):
        torch.testing.assert_close(
            torch.cat(classical_observations[start:start + len(gt)]),
            reference, rtol=0, atol=0,
        )
    for observed in observations:
        torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_batch_noise_matches_individual_frames_and_start_offset():
    obs = torch.arange(7 * 11, dtype=torch.float32).reshape(7, 11)
    reference = torch.cat([
        panel._apply_obs_noise(obs[i:i+1], 0.3, 0.15, 5019 + i)
        for i in range(len(obs))
    ])
    parts = [
        panel._apply_batch_obs_noise(obs[start:end], 0.3, 0.15, 5019, start=start)
        for start, end in ((0, 2), (2, 6), (6, 7))
    ]
    torch.testing.assert_close(torch.cat(parts), reference, rtol=0, atol=0)
    torch.testing.assert_close(
        panel._apply_batch_obs_noise(obs, 0.0, 0.15, 5019), obs, rtol=0, atol=0
    )


def test_resume_requires_matching_provenance():
    provenance = {"seed": 19, "prior": {"sha256": "abc"}, "draws": 4}
    panel._validate_resume({"provenance": provenance, "tasks": {}}, provenance)
    for results in (
        {},
        {"provenance": {**provenance, "seed": 20}},
        {"provenance": {**provenance, "prior": {"sha256": "def"}}},
        {"provenance": {**provenance, "draws": 1}},
    ):
        with pytest.raises(ValueError, match="provenance"):
            panel._validate_resume(results, provenance)
    with pytest.raises(ValueError, match="tasks"):
        panel._validate_resume({"provenance": provenance, "tasks": []}, provenance)


def test_checkpoint_identity_hashes_file(tmp_path):
    path = tmp_path / "checkpoint.bin"
    path.write_bytes(b"test-checkpoint-content")
    identity = panel._checkpoint_identity(str(path), {"epoch": 710, "val_loss": 0.0987})
    assert identity["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity["epoch"] == 710
    path.write_bytes(b"changed")
    assert panel._checkpoint_identity(str(path), {"epoch": 710})["sha256"] != identity["sha256"]


def test_timing_includes_all_draws(monkeypatch):
    monkeypatch.setattr(panel, "summarize_field_metrics", lambda *args, **kwargs: {
        "seconds_per_draw_frame": kwargs["seconds_per_draw_frame"]
    })
    clock = iter([10.0, 20.0])
    monkeypatch.setattr(panel, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(panel, "_sync", lambda device: None)
    _, metrics = _run_dps("sensors_fixed8", batch_size=2, draws=4)
    assert metrics["seconds_per_draw_frame"] == pytest.approx(10.0 / (5 * 4))
    assert metrics["seconds_per_frame"] == pytest.approx(10.0 / 5)


def test_cli_resume_checks_actual_panel_and_config_before_reusing(tmp_path, monkeypatch):
    import json
    import sys

    gt = _fixture_data()[:2].copy()
    monkeypatch.setattr(
        panel, "_load_panel",
        lambda *args: (gt, ["A", "A"], ["s1", "s1"], [175, 185], (0.0, 1000.0)),
    )
    monkeypatch.setattr(panel, "_format_summary_md", lambda results: "# Summary\n")
    calls = []

    def classical(*args):
        calls.append(1)
        return {"bicubic": ({"rmse_k": {"mean": 1.0}, "grad_mae_k": {"mean": 0.0}}, gt)}

    monkeypatch.setattr(panel, "_eval_classical", classical)
    argv = [
        "eval_multitask_panel.py", "--out-dir", str(tmp_path),
        "--tasks", "sr_2x", "--device", "cpu", "--seed", "19",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    panel.main()
    result_path = tmp_path / "results.json"
    original = result_path.read_bytes()
    result = json.loads(original)
    assert result["provenance"]["samples"]["metadata"][0]["frame"] == 175
    assert len(calls) == 1

    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    panel.main()
    assert len(calls) == 1
    assert result_path.read_bytes() == original

    monkeypatch.setattr(sys, "argv", argv[:-1] + ["20", "--resume"])
    with pytest.raises(ValueError, match="provenance"):
        panel.main()
    assert result_path.read_bytes() == original

    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    gt[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="provenance"):
        panel.main()
    assert result_path.read_bytes() == original


def test_ssim_dependency_changes_source_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "__file__", str(tmp_path / "eval_multitask_panel.py"))
    ssim = tmp_path / "spatial_eval.py"
    ssim.write_text("v1")
    before = {"code": panel._code_identity()}
    ssim.write_text("v2")
    with pytest.raises(ValueError, match="provenance"):
        panel._validate_resume({"provenance": before, "tasks": {}}, {"code": panel._code_identity()})
