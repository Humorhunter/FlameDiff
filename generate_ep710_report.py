#!/usr/bin/env python3
"""由统一评测 JSON 生成可核查的中文 test135 报告与 CSV。仅依赖标准库。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


RELEASE_SHA256 = "1e340b3185df4526d25ed31dfb94cca424730df8533a65d28a02debd83a6a871"
TASKS = (
    "sr_2x", "sr_4x", "sr_8x", "sr_16x",
    "sensors_fixed8", "sensors_rand49", "sensors_rand246", "sensors_rand737",
    "sensors_rand246_noise30", "inpaint_center", "inpaint_rand64", "inpaint_stripe",
)
CLASSICAL = {
    "sr": ("bicubic",),
    "sensors": ("voronoi", "idw"),
    "inpaint_center": ("harmonic",),
    "inpaint_rand64": ("harmonic",),
    "inpaint_stripe": ("nearest",),
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scalar(metric: dict[str, Any], key: str, stat: str = "mean") -> float | None:
    value = metric.get(key)
    if isinstance(value, dict):
        value = value.get(stat)
    if isinstance(value, (float, int)) and math.isfinite(value):
        return float(value)
    return None


def fmt(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def checkpoint(data: dict[str, Any]) -> dict[str, Any]:
    return data.get("provenance", {}).get("checkpoints", {}).get("prior") or {}


def check_results(data: dict[str, Any], expected_sha: str) -> None:
    if data.get("n_samples") != 135:
        raise ValueError("新结果必须包含 135 帧")
    ck = checkpoint(data)
    if ck.get("epoch") != 710 or ck.get("sha256", "").lower() != expected_sha.lower():
        raise ValueError("先验权重的 epoch 或 SHA-256 与 ep710 发布权重不符")
    samples = data.get("provenance", {}).get("samples", {})
    metadata = samples.get("metadata", [])
    if len(metadata) != 135:
        raise ValueError("缺少 135 帧的样本元数据")
    identities = {(str(x["case"]), str(x["slice"]), int(x["frame"])) for x in metadata}
    if len(identities) != 135 or {x[2] for x in identities} != {175, 185, 195}:
        raise ValueError("样本身份重复或帧号不符合 test135")
    if len({x[0] for x in identities}) != 9 or len({(x[0], x[1]) for x in identities}) != 45:
        raise ValueError("样本未覆盖 9 工况和 45 个工况切片组合")
    if any(sum(x[0] == case for x in identities) != 15 for case in {x[0] for x in identities}):
        raise ValueError("每个工况必须包含 5 个切片的 15 帧")
    config = data["provenance"]["config"]
    if config.get("panel") != "test135" or set(config.get("tasks", [])) != set(TASKS):
        raise ValueError("配置与 test135 任务清单不一致")
    for key in ("steps", "draws", "train_range", "dps_weight"):
        if data.get(key) != config[key]:
            raise ValueError(f"运行配置不一致: {key}")
    tasks = data.get("tasks", {})
    if set(tasks) != set(TASKS):
        raise ValueError(f"任务集合不完整或包含额外任务，缺少 {sorted(set(TASKS) - set(tasks))}")
    for task in TASKS:
        methods = tasks[task]
        classical = CLASSICAL[task] if task in CLASSICAL else CLASSICAL[task.split("_")[0]]
        learned = (("unet", "fno_4x_zeroshot") if task.startswith("sr_") else
                   ("fno_sensors",) if task.startswith("sensors_") else ("unet_inpaint",))
        for method in (*classical, *learned, "adap_dps"):
            if method not in methods:
                raise ValueError(f"{task} 缺少 {method}")
        for method, metric in methods.items():
            if metric.get("n_samples") != 135 or scalar(metric, "rmse_k") is None:
                raise ValueError(f"{task}/{method} 的样本数或 RMSE 无效")
        dps = methods["adap_dps"]
        if any(scalar(dps, key) is None for key in ("seconds_per_frame", "seconds_per_draw_frame")):
            raise ValueError(f"{task} 缺少耗时")
        if not math.isclose(dps["seconds_per_frame"], data["draws"] * dps["seconds_per_draw_frame"]):
            raise ValueError(f"{task} 总耗时与采样次数不一致")
    if not isinstance(data.get("draws"), int) or data["draws"] < 1:
        raise ValueError("缺少有效的 draws")


def row_for(task: str, method: str, metric: dict[str, Any], draws: int) -> dict[str, Any]:
    row: dict[str, Any] = {"task": task, "method": method, "n_samples": metric["n_samples"]}
    for key in (
        "rmse_k", "rmse_d1_k", "mae_k", "nmae_pct", "ssim", "grad_mae_k", "grad_mae_d1_k",
        "flame_front_rmse_k", "flame_front_grad_mae_k", "iou_1200k",
        "region_rmse_k", "region_mae_k", "hf_power_retention_d1_pct",
        "hf_power_retention_mean_pct", "band_rmse_low_k", "band_rmse_mid_k",
        "band_rmse_high_k", "uncertainty_std_mean", "uncertainty_std_region",
    ):
        row[key] = scalar(metric, key)
    row["rmse_std_k"] = scalar(metric, "rmse_k", "std")
    row["region_rmse_std_k"] = scalar(metric, "region_rmse_k", "std")
    row["seconds_per_draw_frame"] = scalar(metric, "seconds_per_draw_frame")
    row["seconds_per_frame"] = scalar(metric, "seconds_per_frame")
    if row["seconds_per_frame"] is None:
        row["seconds_per_frame"] = row["seconds_per_draw_frame"]
    row["draws"] = draws if method == "adap_dps" else 1
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_report(data: dict[str, Any], rows: list[dict[str, Any]], source: Path,
                 previous: dict[str, Any] | None, historical_fno: list[dict[str, Any]]) -> str:
    ck = checkpoint(data)
    prov = data["provenance"]
    draws = data["draws"]
    gpu = prov.get("runtime", {}).get("gpu") or data["device"]
    lines = [
        "# FlameDiff ep710 统一重建评测",
        "",
        "数据为 test135，共 135 帧，覆盖 9 个已见工况、45 个工况切片组合及帧号 175、185、195。",
        f"先验为第 {ck['epoch']} 轮，SHA-256 为 `{ck['sha256']}`。",
        f"源结果文件为 `{source.name}`，SHA-256 为 `{digest(source)}`。",
        f"推理设备为 {gpu}，扩散步数为 {data.get('steps', '未记录')}，采样次数为 {draws}。",
        f"引导权重为 {data.get('dps_weight', '未记录')}。随机种子、批大小和观测布局指纹见源结果。",
        "",
        "[复现步骤](README.md) · [原始指标](results.json) · [汇总 CSV](metrics.csv) · [分工况 CSV](per_case.csv)",
        "",
        "## 各任务结果",
        "",
        "RMSE、梯度误差和锋面误差单位为 K。RMSE 为逐帧均值 ± 标准差，标准差描述帧间差异。"
        "扩散误差基于采样均值。高频保留率分别列出第一次采样和均值。"
        "耗时为每帧全部采样的批处理摊销时间，确定性方法只运行一次。",
        "",
        "| 任务 | 方法 | RMSE | 单次 RMSE | 区域 RMSE | GradMAE 单次 / 均值 | 锋面 RMSE | SSIM | HF 保留率 单次 / 均值 | 秒/帧 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['task']} | {r['method']} | {fmt(r['rmse_k'])} ± {fmt(r['rmse_std_k'])} "
            f"| {fmt(r['rmse_d1_k'])} | {fmt(r['region_rmse_k'])} "
            f"| {fmt(r['grad_mae_d1_k'])} / {fmt(r['grad_mae_k'])} | {fmt(r['flame_front_rmse_k'])} "
            f"| {fmt(r['ssim'], 4)} | {fmt(r['hf_power_retention_d1_pct'], 1)}% / "
            f"{fmt(r['hf_power_retention_mean_pct'], 1)}% | {fmt(r['seconds_per_frame'], 4)} |"
        )
    lines += [
        "",
        "单次 RMSE 取第一次采样，确定性方法两列相同。详细误差、频带误差、IoU、单次采样梯度、频谱和不确定性见 `metrics.csv`。"
        "分工况 RMSE 见 `per_case.csv`。"
        "高频保留率表示功率比例，不能单独证明相位和锋面位置准确。",
        "",
        "## 历史先验对照",
        "",
    ]
    if previous is None:
        lines.append("未提供历史结果。")
    else:
        lines += [
            "下表比较各次评测的逐帧 RMSE 均值。历史记录缺少完整的权重和观测指纹，"
            "差值仅用于描述，噪声任务尤其需要审慎解读。",
            "",
            "| 任务 | 历史先验 [K] | ep710 [K] | ep710 − 历史 [K] |",
            "|---|---:|---:|---:|",
        ]
        for task in TASKS:
            old = scalar(previous.get("tasks", {}).get(task, {}).get("adap_dps", {}), "rmse_k")
            new = scalar(data["tasks"][task]["adap_dps"], "rmse_k")
            delta = None if old is None or new is None else new - old
            lines.append(f"| {task} | {fmt(old)} | {fmt(new)} | {fmt(delta)} |")
    if historical_fno:
        lines += [
            "",
            "## 独立历史 FNO 基线",
            "",
            "以下数值来自另行运行的历史专训 FNO，使用 test135。"
            "这些结果未与本次评测逐帧核对观测指纹，噪声任务尤其需要配对复测。"
            "源文件名和 SHA-256 见 `historical_fno.csv`。",
            "",
            "| 任务 | RMSE [K] | GradMAE [K] | SSIM |",
            "|---|---:|---:|---:|",
        ]
        for r in historical_fno:
            lines.append(f"| {r['task']} | {fmt(r['rmse_k'])} ± {fmt(r['rmse_std_k'])} "
                         f"| {fmt(r['grad_mae_k'])} | {fmt(r['ssim'], 4)} |")
    lines += [
        "",
        "## 结果来源与限制",
        "",
        "本次评测使用同一先验覆盖超分、测点重建和遮挡。"
        "专用模型的训练倍率、测点密度和遮挡形态以各权重的训练配置为准。"
        "测试帧与训练帧来自相同的九个工况，未见工况需另行验证。",
        "",
        "### 权重来源",
        "",
        "| 权重 | 文件 | 轮次 | SHA-256 |",
        "|---|---|---:|---|",
    ]
    for name, info in sorted(prov.get("checkpoints", {}).items()):
        lines.append(f"| {name} | {info.get('filename', '未记录')} | {info.get('epoch', '未记录')} | `{info.get('sha256', '未记录')}` |")
    lines += [
        "",
        f"样本指纹为 `{prov['samples'].get('sha256', '未记录')}`。"
        "样本清单、观测设置、源码指纹和运行参数保存在源 JSON 中。",
        "",
    ]
    return "\n".join(lines)


def load_historical_fno(sr_path: Path | None, sensors_path: Path | None,
                        train_range: list[float]) -> list[dict[str, Any]]:
    rows = []
    sensor_names = {
        "rand737_clean": "sensors_rand737", "rand246_clean": "sensors_rand246",
        "rand49_clean": "sensors_rand49", "fixed8_clean": "sensors_fixed8",
        "rand246_noise30": "sensors_rand246_noise30",
    }
    for path, mode in ((sr_path, "sr"), (sensors_path, "sensors")):
        if path is None:
            continue
        source = read_json(path)
        if source.get("n_samples") != 135 or source.get("panel") != "test135" or source.get("mode") != mode:
            raise ValueError(f"{path} 必须是 {mode} test135 历史结果")
        if source.get("train_range") != train_range:
            raise ValueError(f"{path} 的训练归一化范围与本次评测不同")
        if mode == "sr":
            values = source["dedicated"]
            mapping = {f"{n}x": f"sr_{n}x" for n in (2, 4, 8, 16)}
        else:
            values = source["sensors_eval"]
            mapping = sensor_names
        source_sha = digest(path)
        for key, task in mapping.items():
            metric = values[key]
            if metric.get("n_samples") != 135 or scalar(metric, "rmse_k") is None:
                raise ValueError(f"{path} 的 {key} 结果无效")
            row = row_for(task, "fno_dedicated" if mode == "sr" else "fno_sensors", metric, 1)
            row.update(source_file=path.name, source_sha256=source_sha)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="ep710 统一评测 results.json")
    parser.add_argument("--frame-metrics", type=Path, help="独立核查导出的逐帧 CSV")
    parser.add_argument("--previous-results", type=Path, help="历史统一评测 results.json")
    parser.add_argument("--historical-fno-sr", type=Path, help="历史专训 FNO 超分 results.json")
    parser.add_argument("--historical-fno-sensors", type=Path, help="历史专训 FNO 测点 results.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--expected-sha256", default=RELEASE_SHA256, help="预期 ep710 权重 SHA-256")
    args = parser.parse_args()
    data = read_json(args.results)
    check_results(data, args.expected_sha256)
    previous = read_json(args.previous_results) if args.previous_results else None
    if previous is not None and previous.get("n_samples") != 135:
        raise ValueError("历史对照必须包含 135 帧")
    if previous is not None and previous.get("train_range") != data.get("train_range"):
        raise ValueError("历史对照与本次评测的训练归一化范围不同")
    historical_fno = load_historical_fno(args.historical_fno_sr, args.historical_fno_sensors, data["train_range"])
    rows = [
        row_for(task, method, metric, data["draws"])
        for task in TASKS
        for method, metric in data["tasks"][task].items()
    ]
    if args.frame_metrics:
        with args.frame_metrics.open(encoding="utf-8", newline="") as stream:
            frames = list(csv.DictReader(stream))
        expected = [(m["case"], m["slice"], m["frame"]) for m in data["provenance"]["samples"]["metadata"]]
        for row in rows:
            if row["method"] != "adap_dps":
                row["rmse_d1_k"] = row["rmse_k"]
                continue
            group = [r for r in frames if r["task"] == row["task"]]
            if [(r["case"], r["slice"], int(r["frame"])) for r in group] != expected:
                raise ValueError("逐帧 CSV 样本顺序或数量不匹配")
            if not math.isclose(sum(float(r["rmse_mean_k"]) for r in group) / len(group),
                                row["rmse_k"], rel_tol=2e-6):
                raise ValueError("逐帧 CSV 与汇总 RMSE 不匹配")
            row["rmse_d1_k"] = sum(float(r["rmse_d1_k"]) for r in group) / len(group)
    per_case = [
        {"task": task, "method": method, "case": case, "rmse_mean_k": rmse}
        for task in TASKS
        for method, metric in data["tasks"][task].items()
        for case, rmse in sorted(metric.get("per_case_rmse_mean", {}).items())
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "metrics.csv", rows)
    write_csv(args.out_dir / "per_case.csv", per_case)
    write_csv(args.out_dir / "historical_fno.csv", historical_fno)
    report = build_report(data, rows, args.results, previous, historical_fno)
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
