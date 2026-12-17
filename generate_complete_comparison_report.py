#!/usr/bin/env python3
"""Generate complete multi-task, spectral, and training comparison report (tables, CSVs, and 5 figures).

Aggregates all verified local benchmarks under ``output/``:
  - Stage-1 AE benchmark (from reports/ae800_linear_vs_old_ae.md)
  - Stage-2 diffusion convergence (0-3000 ep mslatent3 vs Legacy 1-ch)
  - test135 (N=135) 12-task unified benchmark (mslatent3, U-Net, FNO2d, Old best_ep136, classical)
  - test9 (N=9) spectral & Parseval amplitude/phase decomposition (incl. local CPU FNO 4x eval)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model.FNO2d import SpatialFNO
from physics_eval import (
    BAND_LOW_MAX,
    BAND_MID_MAX,
    compute_fourier_eval_plus,
    compute_radial_spectra,
    summarize_field_metrics,
)
from spatial_mmps_observation import SpatialObservation


ROOT = Path("/Users/Admin/Desktop/科创优才")
PHASE2_DIR = ROOT / "output" / "phase2_a100_20261215"
OLD_TEST135_JSON = ROOT / "output" / "test135_pack_20261209" / "results_test135" / "results.json"
OLD_TEST9_DIR = ROOT / "output" / "uncond_T_3000ep_20261130" / "eval_best"
OLD_HIST_JSON = ROOT / "output" / "uncond_T_3000ep_20261130" / "prior_vit" / "train_history.json"
OLD_TRAIN_LOG = ROOT / "output" / "uncond_T_3000ep_20261130" / "train.log"

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "reports" / "complete_benchmark_20261215"
CASES = ["T1030", "T1035", "T1040", "T1045", "T1050", "T1055", "T1060", "T1070", "T1080"]


def _grad_mag(field_2d: np.ndarray) -> np.ndarray:
    dy = field_2d[1:, :-1] - field_2d[:-1, :-1]
    dx = field_2d[:-1, 1:] - field_2d[:-1, :-1]
    return np.sqrt(dy * dy + dx * dx)


@torch.no_grad()
def _infer_fno_test9(ckpt_path: Path, gt_k: np.ndarray, train_range: Tuple[float, float], scale: int) -> np.ndarray:
    lo, hi = train_range
    span = hi - lo
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SpatialFNO(
        "sr",
        modes1=int(ck.get("modes", 24)),
        modes2=int(ck.get("modes", 24)),
        width=int(ck.get("width", 64)),
        n_layers=int(ck.get("n_layers", 4)),
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()

    op = SpatialObservation("sr", sr_scale=scale)
    gt_n = torch.from_numpy(((gt_k - lo) / span).astype(np.float32)).unsqueeze(1)
    obs = op.measure(gt_n)
    proj_n = op.project(model(obs, op), obs)
    return (proj_n.squeeze(1).numpy() * span + lo).astype(np.float32)


def _load_histories() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ms1 = json.loads((PHASE2_DIR / "flamediff_mslatent3" / "prior_vit" / "train_history.json").read_text())
    ms2 = json.loads((PHASE2_DIR / "flamediff_mslatent3_ep3000_lr5e5" / "prior_vit" / "train_history.json").read_text())
    ms_all = [r for r in ms1 if r["epoch"] <= 500] + [r for r in ms2 if r["epoch"] > 500]
    ms_ep = np.array([r["epoch"] for r in ms_all])
    ms_tr = np.array([r["train_loss"] for r in ms_all])
    ms_va = np.array([r["val_loss"] for r in ms_all])
    ms_bi = int(np.argmin(ms_va))

    txt = OLD_TRAIN_LOG.read_text(encoding="utf-8")
    log_pts = [
        (int(m.group(1)), float(m.group(2)), float(m.group(3)))
        for m in re.finditer(r"\[Prior\] ep=\s*(\d+)/\d+ step=\d+ train=([0-9.]+) val_ema=([0-9.]+)", txt)
    ]
    log_pts = [(ep, tr, va) for ep, tr, va in log_pts if ep <= 1250]
    leg_j = json.loads(OLD_HIST_JSON.read_text())
    leg_pts = log_pts + [(r["epoch"], r["train_loss"], r["val_loss"]) for r in leg_j]
    leg_ep = np.array([p[0] for p in leg_pts])
    leg_tr = np.array([p[1] for p in leg_pts])
    leg_va = np.array([p[2] for p in leg_pts])
    leg_bi = int(np.argmin(leg_va))

    return (
        {
            "ep": ms_ep,
            "tr": ms_tr,
            "va": ms_va,
            "best_ep": int(ms_ep[ms_bi]),
            "best_val": float(ms_va[ms_bi]),
            "ep500_val": float(ms_va[ms_ep == 500][0]),
            "ep3000_tr": float(ms_tr[-1]),
            "ep3000_val": float(ms_va[-1]),
        },
        {
            "ep": leg_ep,
            "tr": leg_tr,
            "va": leg_va,
            "best_ep": int(leg_ep[leg_bi]),
            "best_val": float(leg_va[leg_bi]),
            "ep3000_tr": float(leg_tr[-1]),
            "ep3000_val": float(leg_va[-1]),
        },
    )


def _fmt_ms(d: Dict[str, Any], key: str, digits: int = 2, suffix: str = "") -> str:
    if key not in d:
        return "—"
    v = d[key]
    return f"{v['mean']:.{digits}f} ± {v['std']:.{digits}f}{suffix}"


def _fmt_time(spf: float) -> str:
    return f"{spf * 1000:.2f} ms" if spf < 0.05 else f"{spf:.2f} s/draw"


def _write_csv(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate complete benchmark tables, CSVs, and 5 figures.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mt_all = json.loads((PHASE2_DIR / "multitask_mslatent3_test135" / "results.json").read_text())
    mt = mt_all["tasks"]
    train_range = tuple(float(x) for x in mt_all["train_range"])
    fno_sr = json.loads((PHASE2_DIR / "fno_sr_test135" / "results.json").read_text())
    fno_sens = json.loads((PHASE2_DIR / "fno_sensors_test135" / "results.json").read_text())
    old_sr = json.loads(OLD_TEST135_JSON.read_text())["scales"]

    # ----------------------------------------------------------
    # Build test9 complete 6-method field dictionary (incl. FNO 4x CPU)
    # ----------------------------------------------------------
    ms_test9_dir = PHASE2_DIR / "eval_mslatent3_sr_test9"
    fno_ckpt = PHASE2_DIR / "fno_sr_test135" / "fno_sr_4x.pt"
    scales = [2, 4, 8, 16]

    test9_fields: Dict[int, Dict[str, np.ndarray]] = {}
    test9_metrics: Dict[str, Dict[str, Any]] = {}
    test9_fep: Dict[str, Dict[str, Any]] = {}
    test9_curves: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for sc in scales:
        sc_key = f"{sc}x"
        f_ms = np.load(ms_test9_dir / f"fields_{sc_key}_adap_dps.npz")
        f_un = np.load(ms_test9_dir / f"fields_{sc_key}_unet.npz")
        f_bi = np.load(ms_test9_dir / f"fields_{sc_key}_bicubic.npz")
        f_old = np.load(OLD_TEST9_DIR / f"sr_{sc_key}" / "fields.npz")

        gt_k = np.asarray(f_ms["gt_k"], dtype=np.float32)
        gt_old = np.asarray(f_old["gt"][:, 0], dtype=np.float32)
        if not np.allclose(gt_k, gt_old, atol=1e-2):
            raise ValueError(f"test9 GT mismatch at {sc_key}")

        fno_pred = _infer_fno_test9(fno_ckpt, gt_k, train_range, sc)
        preds = {
            "bicubic": np.asarray(f_bi["pred_mean_k"], dtype=np.float32),
            "unet": np.asarray(f_un["pred_mean_k"], dtype=np.float32),
            "fno_4x": fno_pred,
            "old_d1": np.asarray(f_old["pred_d1"][:, 0], dtype=np.float32),
            "old_d4": np.asarray(f_old["pred_mean"][:, 0], dtype=np.float32),
            "ms_d1": np.asarray(f_ms["pred_d1_k"], dtype=np.float32),
            "ms_d4": np.asarray(f_ms["pred_mean_k"], dtype=np.float32),
        }
        test9_fields[sc] = {"gt": gt_k, **preds}
        test9_metrics[sc_key] = {
            m: summarize_field_metrics(arr, gt_k, pred_d1=arr, cases=CASES, train_range=train_range, iou_thresh=1200.0)
            for m, arr in preds.items()
        }
        test9_curves[sc_key] = {m: compute_radial_spectra(arr, gt_k)["radial_curves"] for m, arr in preds.items()}
        fep_res = compute_fourier_eval_plus(gt_k, preds, groups=CASES)
        if fep_res is not None:
            test9_fep[sc_key] = fep_res

    ms_hist, leg_hist = _load_histories()

    # ==========================================================
    # Figure 1: T1050 2x-16x SR 7-column comparison
    # ==========================================================
    idx_1050 = CASES.index("T1050")
    cols_fig1 = [
        ("gt", "DNS GT"),
        ("bicubic", "Bicubic"),
        ("unet", "U-Net (ded)"),
        ("fno_4x", "FNO (4x)"),
        ("old_d1", "Old ep136 (d1)"),
        ("ms_d1", "mslatent3 (d1)"),
        ("ms_d4", "mslatent3 (d4)"),
    ]
    fig, axes = plt.subplots(len(scales), len(cols_fig1), figsize=(2.9 * len(cols_fig1), 2.25 * len(scales)), dpi=180)
    for r, sc in enumerate(scales):
        gt = test9_fields[sc]["gt"][idx_1050]
        vmin, vmax = float(gt.min()), float(gt.max())
        for c, (k, title) in enumerate(cols_fig1):
            ax = axes[r, c]
            img = test9_fields[sc][k][idx_1050]
            ax.imshow(img, cmap="inferno", vmin=vmin, vmax=vmax, origin="lower", aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"T1050 ({sc}x)", fontsize=9.8, fontweight="bold")
            if k != "gt":
                rmse = float(np.sqrt(np.mean((img - gt) ** 2)))
                hf_ret = float(compute_radial_spectra(img[None], gt[None])["per_frame"]["hf_power_retention_pct"][0])
                ax.text(
                    0.03, 0.06, f"RMSE {rmse:.1f}K | HF {hf_ret:.0f}%",
                    transform=ax.transAxes, color="white", fontsize=7.0,
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="black", alpha=0.68),
                )
    fig.suptitle("2x-16x Super-Resolution Temperature Fields on T1050 (frame 185)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_sr_2x_16x_fields_T1050.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================
    # Figure 2: Spectra (4x, 16x) + 16x |grad T| maps (5 methods)
    # ==========================================================
    fig = plt.figure(figsize=(16.0, 8.2), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.35)
    gs_top = gs[0].subgridspec(1, 4, wspace=0.36)
    gs_bot = gs[1].subgridspec(1, 5, wspace=0.08)

    spec_meta = [
        ("unet", "U-Net (ded)", "#1f77b4", "--"),
        ("fno_4x", "FNO (4x)", "#2ca02c", ":"),
        ("old_d1", "Old ep136 (d1)", "#7f7f7f", "--"),
        ("ms_d1", "mslatent3 (d1)", "#d62728", "-"),
        ("ms_d4", "mslatent3 (d4)", "#ff7f0e", "-."),
    ]
    for idx_s, sc in enumerate([4, 16]):
        sc_key = f"{sc}x"
        ax_p = fig.add_subplot(gs_top[0, idx_s * 2])
        ax_e = fig.add_subplot(gs_top[0, idx_s * 2 + 1])
        k = np.asarray(test9_curves[sc_key]["unet"]["k_centers"])
        ax_p.loglog(k, np.maximum(test9_curves[sc_key]["unet"]["e_gt"], 1e-12), color="black", lw=2.2, label="DNS GT")
        for m, lbl, col, ls in spec_meta:
            c = test9_curves[sc_key][m]
            ax_p.loglog(k, np.maximum(c["e_pred"], 1e-12), color=col, ls=ls, lw=1.6, label=lbl)
            ax_e.loglog(k, np.maximum(c["e_err"], 1e-12), color=col, ls=ls, lw=1.6, label=lbl)
        for ax in (ax_p, ax_e):
            ax.axvline(BAND_LOW_MAX, color="#666666", lw=0.8, ls="--", alpha=0.6)
            ax.axvline(BAND_MID_MAX, color="#333333", lw=0.8, ls="--", alpha=0.6)
            ax.grid(True, which="both", ls=":", alpha=0.35)
            ax.set_xlabel("k_r [cycles/px]", fontsize=8.5)
        ax_p.set_title(f"{sc}x Power Spectrum E(k)", fontsize=10, fontweight="bold")
        ax_e.set_title(f"{sc}x Error Spectrum E_err(k)", fontsize=10, fontweight="bold")
        ax_p.set_ylabel("E(k) [K^2]", fontsize=8.8)
        ax_e.set_ylabel("E_err(k) [K^2]", fontsize=8.8)
        if idx_s == 1:
            ax_p.legend(fontsize=7.0, loc="lower left")
            ax_e.legend(fontsize=7.0, loc="lower left")

    gt16 = test9_fields[16]["gt"][idx_1050]
    gmax = float(np.quantile(_grad_mag(gt16), 0.995))
    grad_cols = [
        ("gt", "DNS GT (16x ref)"),
        ("unet", "U-Net 16x"),
        ("fno_4x", "FNO 4x->16x"),
        ("old_d1", "Old ep136 (d1)"),
        ("ms_d1", "mslatent3 (d1)"),
    ]
    for c_idx, (mkey, title) in enumerate(grad_cols):
        ax = fig.add_subplot(gs_bot[0, c_idx])
        arr = test9_fields[16][mkey][idx_1050]
        gm = _grad_mag(arr)
        ax.imshow(gm, cmap="magma", vmin=0.0, vmax=gmax, origin="lower", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"16x |grad T|: {title}", fontsize=9.2, fontweight="bold")
        if mkey != "gt":
            hf = float(compute_radial_spectra(arr[None], gt16[None])["per_frame"]["hf_power_retention_pct"][0])
            gmae = float(np.mean(np.abs(gm - _grad_mag(gt16))))
            ax.text(
                0.03, 0.06, f"|grad| MAE {gmae:.1f} | HF {hf:.0f}%",
                transform=ax.transAxes, color="white", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.68),
            )
    fig.suptitle("Spectral Fidelity (4x & 16x) and 16x Flame-Front |grad T| Recovery (T1050)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.savefig(out_dir / "fig2_spectra_and_flame_fronts.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================
    # Figure 3: test135 12-task quantitative overview
    # ==========================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=180)
    ax = axes[0]
    sr_toks = ["sr_2x", "sr_4x", "sr_8x", "sr_16x"]
    xs = np.arange(len(sr_toks))
    for mkey, lbl, col, ls in [
        ("bicubic", "Bicubic", "#7f8c8d", ":"),
        ("unet", "U-Net (ded)", "#1f77b4", "--"),
        ("fno_4x_zeroshot", "FNO (4x zero-shot)", "#2ca02c", "-."),
        ("adap_dps", "mslatent3 + Adap-DPS (d1)", "#d62728", "-"),
    ]:
        ax.plot(xs, [mt[t][mkey]["hf_power_retention_d1_pct"]["mean"] for t in sr_toks], marker="o", lw=2.0, color=col, ls=ls, label=lbl)
    ax.axhline(100.0, color="black", ls="--", lw=1.1, label="DNS GT (100%)")
    ax.set_xticks(xs); ax.set_xticklabels(["2x", "4x", "8x", "16x"])
    ax.set_ylabel("HF Power Retention [%]")
    ax.set_title("(a) 2x-16x SR High-Frequency Retention (test135)")
    ax.set_ylim(20, 130); ax.grid(True, ls=":", alpha=0.4); ax.legend(fontsize=7.6)

    ax = axes[1]
    sens_toks = ["sensors_rand737", "sensors_rand246", "sensors_rand49", "sensors_fixed8", "sensors_rand246_noise30"]
    sens_lbls = ["737\n(1.5%)", "246\n(0.5%)", "49\n(0.1%)", "Fixed 8", "246\n+30% noise"]
    xs = np.arange(len(sens_toks))
    for mkey, lbl, col, ls in [
        ("voronoi", "Voronoi", "#95a5a6", ":"),
        ("idw", "IDW", "#7f8c8d", "--"),
        ("fno_sensors", "FNO (1.5% trained)", "#2ca02c", "-."),
        ("adap_dps", "mslatent3 + Adap-DPS", "#d62728", "-"),
    ]:
        ax.plot(xs, [mt[t][mkey]["rmse_k"]["mean"] for t in sens_toks], marker="s", lw=2.0, color=col, ls=ls, label=lbl)
    ax.set_xticks(xs); ax.set_xticklabels(sens_lbls, fontsize=8.5)
    ax.set_ylabel("Full-Field RMSE [K] (log)")
    ax.set_yscale("log"); ax.set_title("(b) Sparse Sensors Sparsity & Noise Sweep (test135)")
    ax.grid(True, which="both", ls=":", alpha=0.4); ax.legend(fontsize=7.6)

    ax = axes[2]
    inp_toks = ["inpaint_center", "inpaint_rand64", "inpaint_stripe"]
    inp_lbls = ["Center 96x128", "Random 64x64", "Laser Stripes"]
    x = np.arange(len(inp_toks)); w = 0.25
    cl_vals = [mt["inpaint_center"]["harmonic"]["region_rmse_k"]["mean"], mt["inpaint_rand64"]["harmonic"]["region_rmse_k"]["mean"], mt["inpaint_stripe"]["nearest"]["region_rmse_k"]["mean"]]
    un_vals = [mt[t]["unet_inpaint"]["region_rmse_k"]["mean"] for t in inp_toks]
    dp_vals = [mt[t]["adap_dps"]["region_rmse_k"]["mean"] for t in inp_toks]
    ax.bar(x - w, cl_vals, w, label="Harmonic / Nearest", color="#7f8c8d")
    ax.bar(x, un_vals, w, label="U-Net (center-trained)", color="#1f77b4")
    ax.bar(x + w, dp_vals, w, label="mslatent3 + Adap-DPS", color="#d62728")
    for idx_b, (cv, uv, dv) in enumerate(zip(cl_vals, un_vals, dp_vals)):
        ax.text(idx_b - w, cv + 8, f"{cv:.0f}", ha="center", fontsize=7.5)
        ax.text(idx_b, uv + 8, f"{uv:.0f}", ha="center", fontsize=7.5)
        ax.text(idx_b + w, dv + 8, f"{dv:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(inp_lbls, fontsize=9)
    ax.set_ylabel("Damaged Region RMSE [K]")
    ax.set_title("(c) Multi-Mask Inpainting Generalization (test135)")
    ax.set_ylim(0, 470); ax.grid(True, axis="y", ls=":", alpha=0.4); ax.legend(fontsize=7.6)

    fig.suptitle("Unified Multi-Task Benchmark Overview on test135 (N = 135 frames)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_multitask_test135_overview.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================
    # Figure 4: Per-case stability across 9 regimes (T1030-T1080)
    # ==========================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2), dpi=180)
    panels_pc = [
        ("sr_4x", "4x Super-Resolution", [("bicubic", "Bicubic", "#7f8c8d", ":"), ("unet", "U-Net", "#1f77b4", "--"), ("fno_4x_zeroshot", "FNO 4x", "#2ca02c", "-."), ("adap_dps", "mslatent3 + Adap-DPS", "#d62728", "-")]),
        ("sr_16x", "16x Super-Resolution", [("bicubic", "Bicubic", "#7f8c8d", ":"), ("unet", "U-Net (ded)", "#1f77b4", "--"), ("fno_4x_zeroshot", "FNO 4x (zero-shot)", "#2ca02c", "-."), ("adap_dps", "mslatent3 + Adap-DPS", "#d62728", "-")]),
        ("sensors_rand246", "Sparse Sensors (246 pts / 0.5%)", [("voronoi", "Voronoi", "#95a5a6", ":"), ("idw", "IDW", "#7f8c8d", "--"), ("fno_sensors", "FNO (1.5% trained)", "#2ca02c", "-."), ("adap_dps", "mslatent3 + Adap-DPS", "#d62728", "-")]),
        ("inpaint_rand64", "Random 64x64 Occlusion (Full RMSE)", [("harmonic", "Harmonic", "#7f8c8d", ":"), ("unet_inpaint", "U-Net (center-trained)", "#1f77b4", "--"), ("adap_dps", "mslatent3 + Adap-DPS", "#d62728", "-")]),
    ]
    cx = np.arange(len(CASES))
    for ax, (tok, ttl, mlist) in zip(axes.flat, panels_pc):
        for mkey, lbl, col, ls in mlist:
            pc = mt[tok][mkey]["per_case_rmse_mean"]
            ax.plot(cx, [pc[c] for c in CASES], marker="o", lw=1.9, color=col, ls=ls, label=lbl)
        ax.set_xticks(cx); ax.set_xticklabels(CASES, rotation=25, fontsize=8.5)
        ax.set_ylabel("RMSE [K]"); ax.set_title(ttl, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.45); ax.legend(fontsize=7.8)
    fig.suptitle("Per-Case Generalization Across 9 Flame Regimes (test135, N = 15 frames/case)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(out_dir / "fig4_per_case_stability_T1030_T1080.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================
    # Figure 5: Full 0-3000 epoch training convergence
    # ==========================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=180)
    ax = axes[0]
    ax.plot(ms_hist["ep"], ms_hist["tr"], color="#1f77b4", alpha=0.5, lw=1.0, label="Train Loss (0-3000 ep)")
    ax.plot(ms_hist["ep"], ms_hist["va"], color="#d62728", lw=2.1, label="Val EMA Loss (0-3000 ep)")
    ax.scatter([ms_hist["best_ep"]], [ms_hist["best_val"]], color="#d62728", s=50, zorder=5)
    ax.axvline(ms_hist["best_ep"], color="#d62728", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(500, color="#666666", ls=":", lw=1.0, alpha=0.6)
    ax.annotate(f"Best: ep {ms_hist['best_ep']}\nval_ema = {ms_hist['best_val']:.6f}", xy=(ms_hist["best_ep"], ms_hist["best_val"]), xytext=(ms_hist["best_ep"] + 250, 0.22),
                arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8.5, color="#b01e1e")
    ax.annotate(f"ep 3000\ntrain={ms_hist['ep3000_tr']:.4f}, val={ms_hist['ep3000_val']:.4f}", xy=(3000, ms_hist["ep3000_val"]), xytext=(1900, 0.36),
                arrowprops=dict(arrowstyle="->", color="#333333"), fontsize=8.3, color="#333333")
    ax.set_title("mslatent3 Stage-2 Full Training Curve (0-3000 ep)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Diffusion Epsilon MSE (log)")
    ax.set_yscale("log"); ax.grid(True, which="both", ls=":", alpha=0.4); ax.legend(fontsize=8.4)

    ax2 = axes[1]
    ax2.plot(leg_hist["ep"], leg_hist["va"], color="#7f7f7f", lw=1.8, label=f"Legacy 1-ch Val EMA (best ep~{leg_hist['best_ep']}: {leg_hist['best_val']:.4f})")
    ax2.plot(ms_hist["ep"], ms_hist["va"], color="#d62728", lw=2.2, label=f"mslatent3 3-ch Val EMA (best ep {ms_hist['best_ep']}: {ms_hist['best_val']:.4f})")
    ax2.scatter([leg_hist["best_ep"]], [leg_hist["best_val"]], color="#555555", s=45, zorder=5)
    ax2.scatter([ms_hist["best_ep"]], [ms_hist["best_val"]], color="#d62728", s=45, zorder=5)
    ax2.annotate(f"Legacy ep 3000: {leg_hist['ep3000_val']:.3f}", xy=(2200, float(leg_hist["va"][leg_hist["ep"] == 2200][0])), xytext=(1550, 0.39),
                 arrowprops=dict(arrowstyle="->", color="#555555"), fontsize=8.4, color="#444444")
    ax2.annotate(f"mslatent3 ep 3000: {ms_hist['ep3000_val']:.3f}", xy=(2500, float(ms_hist["va"][ms_hist["ep"] == 2500][0])), xytext=(1550, 0.21),
                 arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8.4, color="#b01e1e")
    ax2.set_title("Validation EMA Trajectory: mslatent3 vs Legacy 1-ch", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation EMA Loss")
    ax2.set_ylim(0.06, 0.55); ax2.grid(True, ls=":", alpha=0.4); ax2.legend(fontsize=8.3, loc="upper left")
    plt.tight_layout()
    fig.savefig(out_dir / "fig5_training_convergence_0_3000ep.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================
    # Generate 4 CSV tables + Complete 7-table report.md
    # ==========================================================
    sr_csv_rows = []
    for sc in scales:
        sc_key = f"{sc}x"
        candidates = [
            ("Bicubic", mt[f"sr_{sc_key}"]["bicubic"]),
            ("U-Net (dedicated)", mt[f"sr_{sc_key}"]["unet"]),
        ]
        if sc != 4 and "unet_4x_cross" in old_sr[sc_key]:
            candidates.append(("U-Net (4x cross)", old_sr[sc_key]["unet_4x_cross"]))
        candidates.append(("FNO2d (dedicated)", fno_sr["dedicated"][sc_key]))
        if sc != 4:
            candidates.append(("FNO2d (4x zero-shot)", mt[f"sr_{sc_key}"]["fno_4x_zeroshot"]))
        candidates.append(("Old best_ep136 + Adap-DPS", old_sr[sc_key]["adap_dps"]))
        candidates.append(("New mslatent3 + Adap-DPS", mt[f"sr_{sc_key}"]["adap_dps"]))

        for mname, d in candidates:
            sr_csv_rows.append([
                sc_key, mname,
                f"{d['rmse_k']['mean']:.2f}", f"{d['rmse_k']['std']:.2f}",
                f"{d['mae_k']['mean']:.2f}", f"{d['nmae_pct']['mean']:.2f}",
                f"{d['grad_mae_k']['mean']:.2f}" if "grad_mae_k" in d else "",
                f"{d['flame_front_rmse_k']['mean']:.2f}" if "flame_front_rmse_k" in d else "",
                f"{d['ssim']['mean']:.4f}", f"{d['iou_1200k']['mean']:.3f}",
                f"{d['hf_pct_d1']['mean']:.2f}",
                f"{d['hf_power_retention_d1_pct']['mean']:.1f}" if "hf_power_retention_d1_pct" in d else "",
                f"{d['hf_power_retention_mean_pct']['mean']:.1f}" if "hf_power_retention_mean_pct" in d else "",
                f"{d['band_rmse_low_k']['mean']:.1f}/{d['band_rmse_mid_k']['mean']:.1f}/{d['band_rmse_high_k']['mean']:.1f}" if "band_rmse_low_k" in d else "",
                _fmt_time(d["seconds_per_draw_frame"]),
            ])
    _write_csv(
        out_dir / "table_sr_test135.csv",
        ["Scale", "Method", "RMSE_mean_K", "RMSE_std_K", "MAE_K", "NMAE_pct", "GradMAE_K", "FrontRMSE_K", "SSIM", "IoU_1200K", "HF_pct_d1", "HF_Ret_d1_pct", "HF_Ret_mean_pct", "Band_RMSE_LMH_K", "Runtime"],
        sr_csv_rows,
    )

    sens_csv_rows = []
    for tok in ("sensors_rand737", "sensors_rand246", "sensors_rand49", "sensors_fixed8", "sensors_rand246_noise30"):
        for mkey in ("voronoi", "idw", "fno_sensors", "adap_dps"):
            d = mt[tok][mkey]
            sens_csv_rows.append([
                tok, mkey, f"{d['rmse_k']['mean']:.2f}", f"{d['rmse_k']['std']:.2f}",
                f"{d['mae_k']['mean']:.2f}", f"{d['grad_mae_k']['mean']:.2f}",
                f"{d['flame_front_rmse_k']['mean']:.2f}", f"{d['ssim']['mean']:.4f}",
                f"{d['iou_1200k']['mean']:.3f}",
                f"{d['hf_power_retention_d1_pct']['mean']:.1f}",
                f"{d['hf_power_retention_mean_pct']['mean']:.1f}",
                f"{d['uncertainty_std_mean']['mean']:.2f}" if "uncertainty_std_mean" in d else "0.00",
                _fmt_time(d["seconds_per_draw_frame"]),
            ])
    _write_csv(
        out_dir / "table_sensors_test135.csv",
        ["Task", "Method", "RMSE_mean_K", "RMSE_std_K", "MAE_K", "GradMAE_K", "FrontRMSE_K", "SSIM", "IoU_1200K", "HF_Ret_d1_pct", "HF_Ret_mean_pct", "Uncertainty_std_K", "Runtime"],
        sens_csv_rows,
    )

    inp_csv_rows = []
    for tok, cl_key in [("inpaint_center", "harmonic"), ("inpaint_rand64", "harmonic"), ("inpaint_stripe", "nearest")]:
        for mkey in (cl_key, "unet_inpaint", "adap_dps"):
            d = mt[tok][mkey]
            inp_csv_rows.append([
                tok, mkey, f"{d['rmse_k']['mean']:.2f}", f"{d['rmse_k']['std']:.2f}",
                f"{d['region_rmse_k']['mean']:.2f}", f"{d['region_rmse_k']['std']:.2f}",
                f"{d['grad_mae_k']['mean']:.2f}", f"{d['flame_front_rmse_k']['mean']:.2f}",
                f"{d['ssim']['mean']:.4f}",
                f"{d['hf_power_retention_d1_pct']['mean']:.1f}",
                f"{d['hf_power_retention_mean_pct']['mean']:.1f}",
                f"{d['uncertainty_std_region']['mean']:.2f}" if "uncertainty_std_region" in d else "0.00",
                _fmt_time(d["seconds_per_draw_frame"]),
            ])
    _write_csv(
        out_dir / "table_inpaint_test135.csv",
        ["Task", "Method", "Full_RMSE_K", "Full_RMSE_std_K", "Region_RMSE_K", "Region_RMSE_std_K", "GradMAE_K", "FrontRMSE_K", "SSIM", "HF_Ret_d1_pct", "HF_Ret_mean_pct", "Region_Uncertainty_std_K", "Runtime"],
        inp_csv_rows,
    )

    pc_csv_rows = []
    for tok, mkey in [
        ("sr_4x", "unet"), ("sr_4x", "fno_4x_zeroshot"), ("sr_4x", "adap_dps"),
        ("sr_16x", "unet"), ("sr_16x", "fno_4x_zeroshot"), ("sr_16x", "adap_dps"),
        ("sensors_rand246", "fno_sensors"), ("sensors_rand246", "adap_dps"),
        ("sensors_fixed8", "fno_sensors"), ("sensors_fixed8", "adap_dps"),
        ("inpaint_center", "unet_inpaint"), ("inpaint_center", "adap_dps"),
        ("inpaint_rand64", "unet_inpaint"), ("inpaint_rand64", "adap_dps"),
    ]:
        pc = mt[tok][mkey]["per_case_rmse_mean"]
        pc_csv_rows.append([tok, mkey] + [f"{pc[c]:.2f}" for c in CASES])
    _write_csv(out_dir / "table_per_case_test135.csv", ["Task", "Method"] + CASES, pc_csv_rows)

    # Assemble Markdown report with 7 complete tables
    md: List[str] = [
        "# 湍流火焰场全套对比实验总报告（Stage-1 AE / Stage-2 3000轮收敛 / test135 12任务 / 频谱与火焰锋面）",
        "",
        "> 汇总日期：2026-12-15 | 评测基准：严格无时间泄漏 `test135`（`N = 135` 帧，9 工况 × 5 切片 × `175/185/195` 帧）与 `test9`（`N = 9` 帧）",
        "",
        "## 表 1：Stage-1 自编码器压缩演进（`test full`，`N = 1,350` 帧）",
        "",
        "| 模型 | 潜空间结构 | 重建 RMSE [K] | MAE [K] | PSNR [dB] | SSIM | GradMAE [K] | HF 能量占比（GT 0.62%） |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        "| 旧版 `EnDecoder_new` (`ep 39`) | 1×48×64 (tanh/relu) | 12.85 ± 1.81 | 6.24 ± 0.60 | 40.40 | 0.9838 | 3.94 | 0.36% |",
        "| `AE800-linear` (`ep 791`) | 1×48×64 (linear) | 7.58 ± 0.80 | 4.66 ± 0.44 | 44.93 | 0.9937 | 2.40 | 0.54% |",
        "| **`mslatent3 AE` (`ep 664 best`)** | **3×48×64 三级联合** | **4.04 ± 1.05** | **3.28 ± 1.22** | **50.64** | **0.9992** | **0.98** | **0.62%（能量占比与真值相同）** |",
        "",
        "## 表 2：Stage-2 无条件扩散先验收敛与过拟合行为（0–3000 轮）",
        "",
        "| 先验模型 | 潜空间张量 | 最佳轮次 (`best.pt`) | 最佳 `val_ema` | `ep 500` `val_ema` | `ep 3000` `train` | `ep 3000` `val_ema` | 说明 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| 旧版 1-ch ViT (`uncond_T_3000ep`) | `1×48×64` | ~`ep {leg_hist['best_ep']}` (`ep 136`) | `{leg_hist['best_val']:.6f}` | — | `{leg_hist['ep3000_tr']:.6f}` | `{leg_hist['ep3000_val']:.6f}` | 后期明显过拟合 |",
        f"| **`mslatent3` 3-ch ViT** | `3×48×64` | **`ep {ms_hist['best_ep']}`** | **`{ms_hist['best_val']:.6f}`** | `{ms_hist['ep500_val']:.6f}` | `{ms_hist['ep3000_tr']:.6f}` | `{ms_hist['ep3000_val']:.6f}` | 泛化窗口更长且过拟合显著更温和 |",
        "",
        "## 表 3：`2×–16×` 空间超分辨率全方法全指标对比（`test135`，`N = 135` 帧，`mean ± std`）",
        "",
        "> 说明：`test135` 中的 `New mslatent3 + Adap-DPS` 来自首段 500 轮训练。该阶段最佳快照为 ep497（`val_ema=0.100750`），末轮 ep500 为 0.100757。旧评测未记录权重哈希，无法确认加载轮次。[ep710 独立复测](../ep710_test135/report.md) 另列。旧表的扩散耗时按单次采样计，误差取四次采样均值，噪声未保证逐帧配对；`Old best_ep136` 来自 12-09 `results_test135` 原始记录；`FNO2d` 专用与 `4×` 零样本来自同批 `test135` 实测。",
        "",
        "| 倍率 | 方法 | 权重套数 | RMSE [K] | MAE [K] | NMAE [%] | GradMAE [K] | 锋面 RMSE [K] | SSIM | 1200K IoU | HF 保留率 (d1/mean) | 低/中/高频误差 [K] | 耗时 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sc in scales:
        sc_key = f"{sc}x"
        rows_sc = [
            ("`Bicubic`", "0", mt[f"sr_{sc_key}"]["bicubic"]),
            ("监督 `U-Net`（专用）", "4", mt[f"sr_{sc_key}"]["unet"]),
        ]
        if sc != 4 and "unet_4x_cross" in old_sr[sc_key]:
            rows_sc.append(("监督 `U-Net`（复用 4×）", "1", old_sr[sc_key]["unet_4x_cross"]))
        rows_sc.append(("`FNO2d`（专用）", "4", fno_sr["dedicated"][sc_key]))
        if sc != 4:
            rows_sc.append(("`FNO2d`（复用 4× 零样本）", "1", mt[f"sr_{sc_key}"]["fno_4x_zeroshot"]))
        rows_sc.append(("旧版 `best_ep136 + Adap-DPS`", "1", old_sr[sc_key]["adap_dps"]))
        rows_sc.append(("**新版 `mslatent3 + Adap-DPS`**", "**1 (统一)**", mt[f"sr_{sc_key}"]["adap_dps"]))

        first = True
        for mname, n_w, d in rows_sc:
            sc_col = f"**{sc_key}**" if first else ""
            first = False
            gmae = _fmt_ms(d, "grad_mae_k", 2)
            frmse = f"{d['flame_front_rmse_k']['mean']:.2f}" if "flame_front_rmse_k" in d else "—"
            if "hf_power_retention_d1_pct" in d:
                hf_str = f"{d['hf_power_retention_d1_pct']['mean']:.1f}% / {d['hf_power_retention_mean_pct']['mean']:.1f}%"
            else:
                hf_str = f"HF {d['hf_pct_d1']['mean']:.2f}%"
            if "band_rmse_low_k" in d:
                b_str = f"{d['band_rmse_low_k']['mean']:.1f} / {d['band_rmse_mid_k']['mean']:.1f} / {d['band_rmse_high_k']['mean']:.1f}"
            else:
                b_str = "—"
            md.append(
                f"| {sc_col} | {mname} | {n_w} | {_fmt_ms(d, 'rmse_k')} | {d['mae_k']['mean']:.2f} | {d['nmae_pct']['mean']:.2f}% | "
                f"{gmae} | {frmse} | {d['ssim']['mean']:.4f} | {d['iou_1200k']['mean']:.3f} | {hf_str} | {b_str} | {_fmt_time(d['seconds_per_draw_frame'])} |"
            )

    md.extend([
        "",
        "## 表 4：`test9` 频谱与 Parseval 幅度/相位误差深度拆解（`4× / 8× / 16×` 同口径，`N = 9` 帧）",
        "",
        "| 倍率 | 方法 | RMSE [K] | `GradMAE` [K] | 锋面 RMSE [K] | HF 保留率 [%] | 低/中/高频段 RMSE [K] | 方向谱 `D_overall` | 幅度误差 MSE (占比) | 相位误差 MSE (占比) | `paper27` NRMSE (all/high) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    t9_labels = [
        ("bicubic", "`Bicubic`"),
        ("unet", "监督 `U-Net`"),
        ("fno_4x", "`FNO2d (4×)`"),
        ("old_d1", "旧 `ep136 (d1)`"),
        ("old_d4", "旧 `ep136 (d4)`"),
        ("ms_d1", "**`mslatent3 (d1)`**"),
        ("ms_d4", "**`mslatent3 (d4)`**"),
    ]
    for sc in [4, 8, 16]:
        sc_key = f"{sc}x"
        first = True
        for mkey, mlbl in t9_labels:
            m = test9_metrics[sc_key][mkey]
            fep = test9_fep[sc_key][mkey]
            p0, p1 = fep["parseval_axis0"], fep["parseval_axis1"]
            tot = 0.5 * (p0["total_mse"] + p1["total_mse"])
            mag = 0.5 * (p0["magnitude_mse"] + p1["magnitude_mse"])
            pha = 0.5 * (p0["phase_mse"] + p1["phase_mse"])
            p27 = fep["paper27_nrmse_sp"]
            sc_col = f"**{sc_key}**" if first else ""
            first = False
            b_str = f"{m['band_rmse_low_k']['mean']:.1f}/{m['band_rmse_mid_k']['mean']:.1f}/{m['band_rmse_high_k']['mean']:.1f}"
            md.append(
                f"| {sc_col} | {mlbl} | {m['rmse_k']['mean']:.2f} | {m['grad_mae_k']['mean']:.2f} | {m['flame_front_rmse_k']['mean']:.2f} | "
                f"{m['hf_power_retention_d1_pct']['mean']:.1f}% | {b_str} | {fep['directional_psd']['D_overall']:.4f} | "
                f"{mag:.1f} ({100*mag/max(tot,1e-12):.1f}%) | {pha:.1f} ({100*pha/max(tot,1e-12):.1f}%) | "
                f"{p27['all']:.4f} / {p27['high']:.4f} |"
            )

    md.extend([
        "",
        "## 表 5：稀疏测点重建与抗噪鲁棒性全对比（`test135`，`N = 135` 帧）",
        "",
        "| 工况（稀疏度 / 噪声） | 方法 | 全场 RMSE [K] | MAE [K] | GradMAE [K] | 锋面 RMSE [K] | SSIM | 1200K IoU | HF 保留率 (d1/mean) | 多样本不确定度 std [K] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    sens_names = {
        "sensors_rand737": "随机 `737` 点 (`1.5%`, ID)",
        "sensors_rand246": "随机 `246` 点 (`0.5%`, OOD)",
        "sensors_rand49": "随机 `49` 点 (`0.1%`, OOD)",
        "sensors_fixed8": "固定 `8` 点 (`0.016%`, OOD)",
        "sensors_rand246_noise30": "随机 `246` 点 + `30%` 噪声",
    }
    for tok in ("sensors_rand737", "sensors_rand246", "sensors_rand49", "sensors_fixed8", "sensors_rand246_noise30"):
        first = True
        for mkey, mlbl in [("voronoi", "`Voronoi`"), ("idw", "`IDW`"), ("fno_sensors", "`FNO-Sensors` (1.5%训)"), ("adap_dps", "**`mslatent3 + Adap-DPS`**")]:
            d = mt[tok][mkey]
            tcol = f"**{sens_names[tok]}**" if first else ""
            first = False
            ustd = f"{d['uncertainty_std_mean']['mean']:.2f}" if "uncertainty_std_mean" in d else "—"
            md.append(
                f"| {tcol} | {mlbl} | {_fmt_ms(d, 'rmse_k')} | {d['mae_k']['mean']:.2f} | {d['grad_mae_k']['mean']:.2f} | "
                f"{d['flame_front_rmse_k']['mean']:.2f} | {d['ssim']['mean']:.4f} | {d['iou_1200k']['mean']:.3f} | "
                f"{d['hf_power_retention_d1_pct']['mean']:.1f}% / {d['hf_power_retention_mean_pct']['mean']:.1f}% | {ustd} |"
            )

    md.extend([
        "",
        f"> 补充：`FNO-Sensors` 单独噪声扫描（`246` 点，`0% / 10% / 30% / 50%` 噪声）RMSE 分别为 `{fno_sens['sensors_eval']['rand246_clean']['rmse_k']['mean']:.2f} / {fno_sens['sensors_eval']['rand246_noise10']['rmse_k']['mean']:.2f} / {fno_sens['sensors_eval']['rand246_noise30']['rmse_k']['mean']:.2f} / {fno_sens['sensors_eval']['rand246_noise50']['rmse_k']['mean']:.2f} K`（HF 保留率在 50% 噪声下畸变至 `{fno_sens['sensors_eval']['rand246_noise50']['hf_power_retention_d1_pct']['mean']:.1f}%`）。",
        "",
        "## 表 6：多形态遮挡修复与泛化对比（`test135`，`N = 135` 帧）",
        "",
        "| 遮挡工况 | 方法 | 全场 RMSE [K] | 遮挡区 RMSE [K] | GradMAE [K] | 锋面 RMSE [K] | SSIM | HF 保留率 (d1/mean) | 遮挡区不确定度 std [K] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    inp_specs = [
        ("inpaint_center", "中心 `96×128` 遮挡", "harmonic", "`Harmonic`"),
        ("inpaint_rand64", "随机 `64×64` 缺块 (OOD)", "harmonic", "`Harmonic`"),
        ("inpaint_stripe", "竖向激光条带遮挡 (OOD)", "nearest", "`Nearest`"),
    ]
    for tok, tlbl, cl_key, cl_lbl in inp_specs:
        first = True
        for mkey, mlbl in [(cl_key, cl_lbl), ("unet_inpaint", "`U-Net` (中心遮挡专训)"), ("adap_dps", "**`mslatent3 + Adap-DPS`**")]:
            d = mt[tok][mkey]
            tcol = f"**{tlbl}**" if first else ""
            first = False
            ustd = f"{d['uncertainty_std_region']['mean']:.2f}" if "uncertainty_std_region" in d else "—"
            md.append(
                f"| {tcol} | {mlbl} | {_fmt_ms(d, 'rmse_k')} | {_fmt_ms(d, 'region_rmse_k')} | {d['grad_mae_k']['mean']:.2f} | "
                f"{d['flame_front_rmse_k']['mean']:.2f} | {d['ssim']['mean']:.4f} | "
                f"{d['hf_power_retention_d1_pct']['mean']:.1f}% / {d['hf_power_retention_mean_pct']['mean']:.1f}% | {ustd} |"
            )

    md.extend([
        "",
        "## 表 7：分工况（`T1030–T1080`）鲁棒性对比（`test135`，每工况 15 帧均值 RMSE [K]）",
        "",
        "| 代表任务 | 方法 | " + " | ".join(CASES) + " |",
        "|---|---|" + "|".join(["---:"] * len(CASES)) + "|",
    ])
    for tok, mkey, lbl in [
        ("sr_4x", "unet", "`4× SR` · `U-Net`"),
        ("sr_4x", "fno_4x_zeroshot", "`4× SR` · `FNO`"),
        ("sr_4x", "adap_dps", "`4× SR` · **`mslatent3`**"),
        ("sr_16x", "unet", "`16× SR` · `U-Net (ded)`"),
        ("sr_16x", "fno_4x_zeroshot", "`16× SR` · `FNO 4×`"),
        ("sr_16x", "adap_dps", "`16× SR` · **`mslatent3`**"),
        ("sensors_rand246", "fno_sensors", "`246测点` · `FNO`"),
        ("sensors_rand246", "adap_dps", "`246测点` · **`mslatent3`**"),
        ("sensors_fixed8", "fno_sensors", "`8测点` · `FNO`"),
        ("sensors_fixed8", "adap_dps", "`8测点` · **`mslatent3`**"),
        ("inpaint_center", "unet_inpaint", "`中心遮挡` · `U-Net`"),
        ("inpaint_center", "adap_dps", "`中心遮挡` · **`mslatent3`**"),
        ("inpaint_rand64", "unet_inpaint", "`随机64×64` · `U-Net`"),
        ("inpaint_rand64", "adap_dps", "`随机64×64` · **`mslatent3`**"),
    ]:
        pc = mt[tok][mkey]["per_case_rmse_mean"]
        md.append(f"| `{tok}` | {lbl} | " + " | ".join(f"{pc[c]:.2f}" for c in CASES) + " |")

    md.extend([
        "",
        "## 附图索引",
        "",
        "1. ![2×–16× 超分温度场对比](./fig1_sr_2x_16x_fields_T1050.png)",
        "2. ![4×/16× 功率谱误差谱与火焰锋面梯度](./fig2_spectra_and_flame_fronts.png)",
        "3. ![test135 12 任务统一性能总览](./fig3_multitask_test135_overview.png)",
        "4. ![T1030–T1080 九工况分工况稳定性](./fig4_per_case_stability_T1030_T1080.png)",
        "5. ![0–3000 轮 Stage-2 训练收敛曲线](./fig5_training_convergence_0_3000ep.png)",
        "",
        "## CSV 数据表",
        "- [table_sr_test135.csv](./table_sr_test135.csv)",
        "- [table_sensors_test135.csv](./table_sensors_test135.csv)",
        "- [table_inpaint_test135.csv](./table_inpaint_test135.csv)",
        "- [table_per_case_test135.csv](./table_per_case_test135.csv)",
        "",
    ])
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Generated complete report, 4 CSVs, and 5 figures in {out_dir}")


if __name__ == "__main__":
    main()
