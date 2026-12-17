# FlameDiff 阶段进度报告目录

| 日期 | 报告 | 核心内容 |
|---|---|---|
| **2026-12-17** | [ep710 统一复测](./ep710_test135/report.md) · [复现步骤](./ep710_test135/README.md) | test135 的 12 项任务、逐帧配对噪声、4 次采样总耗时、逐工况误差和模型指纹 |
| 2026-12-15 | [`complete_benchmark_20261215/report.md`](./complete_benchmark_20261215/report.md) | Stage-1 AE 演进、Stage-2 3000 轮收敛、`test135` 12 任务全对比（`mslatent3` vs `U-Net` vs `FNO2d` vs 旧版）、频谱幅度/相位拆解、4 份 CSV 与 5 张图集 |
| 2026-12-15 | [`spectral_gradient_analysis_20261215/report.md`](./spectral_gradient_analysis_20261215/report.md) | `test9` 旧版 `best_ep136` vs `U-Net` vs `Bicubic` 2D 误差谱、温度梯度与高频相消专题分析 |
| 2026-12-14 | [`ae800_linear_vs_old_ae.md`](./ae800_linear_vs_old_ae.md) | 旧 AE / AE800-linear / mslatent3 AE 三者 test full / test9 / train-val-test / per-case 对比、重建指标与视觉误差图 |
| 2026-12-03 | [`progress_report_20261203.md`](./progress_report_20261203.md) | 单场温度 `T` 的 `2×–16×` 超分辨率（`Adap-DPS`）、`test135` 大样本（`N=135`, `mean ± std`）对比、3000 轮收敛消融及架构图解 |
| 2026-11-26 | [`progress_report_20261126.md`](./progress_report_20261126.md) | 三物理场 `(T, OH, HO2)` 多任务重建、`Adap-W-MMPS` / `Adap-DPS`、跨场反演与 30% 噪声鲁棒性探索 |
