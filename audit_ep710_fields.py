"""Independently verify test135 fields and export paired frame-level metrics.

Run inside the repository with --run-dir pointing at eval_multitask_panel.py
--save-fields outputs. Temperature arrays stay local. Only summaries are exported.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from generate_ep710_report import TASKS, RELEASE_SHA256, check_results, read_json, write_csv


def per_frame(gt, pred):
    delta = pred.astype(np.float64) - gt
    rmse = np.sqrt(np.mean(delta ** 2, axis=(1, 2)))
    grad = np.hypot(np.diff(gt, axis=1)[:, :, :-1], np.diff(gt, axis=2)[:, :-1, :])
    front = grad >= np.quantile(grad, 0.9, axis=(1, 2), keepdims=True)
    mse_front = np.sum(delta[:, :-1, :-1] ** 2 * front, axis=(1, 2)) / front.sum(axis=(1, 2))
    return rmse, np.sqrt(mse_front)


def audit(root, data):
    check_results(data, RELEASE_SHA256)
    panel = data["provenance"]["samples"]
    rows = []
    for task in TASKS:
        path = root / f"fields_{task}_adap_dps.npz"
        with np.load(path, allow_pickle=False) as fields:
            gt, pred, first, spread = (fields[k] for k in ("gt_k", "pred_mean_k", "pred_d1_k", "pred_std_k"))
        if hashlib.sha256(gt.tobytes()).hexdigest() != panel["sha256"]:
            raise ValueError(f"{task} ground truth differs from manifest")
        if any(x.shape != (135, 192, 256) or not np.isfinite(x).all() for x in (gt, pred, first, spread)):
            raise ValueError(f"{task} invalid shape or nonfinite field")
        if spread.min() < 0:
            raise ValueError(f"{task} negative standard deviation")
        gt = gt.astype(np.float64)
        mean_err, mean_front = per_frame(gt, pred)
        first_err, first_front = per_frame(gt, first)
        metrics = data["tasks"][task]["adap_dps"]
        for key, series in (("rmse_k", mean_err), ("flame_front_rmse_k", mean_front),
                            ("uncertainty_std_mean", spread.astype(float).mean(axis=(1, 2)))):
            np.testing.assert_allclose([series.mean(), series.std()],
                                       [metrics[key]["mean"], metrics[key]["std"]],
                                       rtol=2e-6, atol=1e-6, err_msg=task + "/" + key)
        # Population variance over draws. This identity recovers mean draw MSE,
        # without assuming iid samples or conflating mean RMSE with RMS RMSE.
        variance = (spread.astype(np.float64)**2).mean(axis=(1, 2))
        for i, meta in enumerate(panel["metadata"]):
            rows.append(dict(task=task, **meta, rmse_mean_k=mean_err[i], rmse_d1_k=first_err[i],
                             front_mean_k=mean_front[i], front_d1_k=first_front[i],
                             spread_rms_k=np.sqrt(variance[i]),
                             mean_of_draw_mse_k2=mean_err[i]**2 + variance[i]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = read_json(args.run_dir / "results.json")
    write_csv(args.out, audit(args.run_dir, data))
