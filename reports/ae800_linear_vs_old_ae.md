# AE 三者测试对比：旧 AE / AE800-linear / mslatent3

- 日期：2026-12-14
- 测试数据：`dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256`
- 主要评测集：test split，帧范围 `[170, 200)`，45 个序列 × 30 帧 = **1350 帧**
- 辅助评测集：test9 canonical panel（9 个 case 的中层切片、中间帧）

## 结论

- **mslatent3 AE 明显优于 AE800-linear 和旧 AE**：test full RMSE 从旧 AE 的 **12.85 K**、
  AE800-linear 的 **7.58 K** 降到 **4.04 K**。
- 相比旧 AE，mslatent3 的 RMSE 降低 **68.6%**；相比 AE800-linear 降低
  **46.7%**。
- PSNR：旧 AE **40.40 dB** → AE800-linear **44.93 dB** → mslatent3 **50.64 dB**。
- SSIM：旧 AE **0.9838** → AE800-linear **0.9937** → mslatent3 **0.9992**。
- GradMAE：旧 AE **3.94 K** → AE800-linear **2.40 K** → mslatent3 **0.98 K**。
- HF energy：旧 AE **0.36%** → AE800-linear **0.54%** → mslatent3 **0.62%**，GT **0.62%**。
  mslatent3 基本恢复了 GT 的高频能量。
- 9 个 case 上 mslatent3 全部优于旧 AE 和 AE800-linear；相对旧 AE 的 RMSE 降幅约 **59%–77%**。
- **mslatent3 后期有轻微退化/过拟合**：best epoch **664/800**，
  val MSE **7.1082e-06**；last val MSE **1.2723e-05**。
  因此必须使用 `best.pt`，不要使用 `last.pt`。
- AE800-linear best 为 epoch **791/800**，val MSE **3.1436e-05**；
  last val MSE **3.2044e-05**，没有明显退化。

## 模型与评测设置

| 项目 | 旧 AE | AE800-linear | mslatent3 AE |
|---|---|---|---|
| checkpoint | `weights/EnDecoder_new.ckpt` | `weights/autoencoder_best_ep791.pt` (Git LFS) | `outputs/flamediff_mslatent3/autoencoder/best.pt` (local) |
| 架构 | legacy `AutoEnDecoder` | legacy `AutoEnDecoder` | `MultiScaleLatentAutoEnDecoder` |
| latent / output activation | tanh / relu | linear / linear | linear / linear |
| latent 结构 | 单通道 | 单通道 | 三级 joint latent，3 通道 |
| 训练轮数 | 旧阶段一 ckpt（epoch 39） | 791/800 best | 664/800 best |
| T 范围 | [304.4445, 1638.0281] K | [304.4445, 1634.2104] K | [304.4445, 1634.2104] K |

说明：

- 三个模型都按各自的训练归一化范围反归一化到物理温度后计算 RMSE/MAE/GradMAE/IoU。
- PSNR 和 SSIM 在 normalized `[0,1]` 域计算。
- `eval_autoencoder.py` 已更新：latent 统计从模型实际的 `latent_channels` 推断，
  因此 mslatent3 的 3 通道 joint latent 能正确输出 std / saturation。
- mslatent3 的 3 个 latent std 分别为 `0.0283, 0.0187, 0.0715`，三个通道均无饱和。
- 原始评测结果在 `outputs/ae_compare/`，汇总表在 `outputs/ae_compare/summary_three_models.{json,csv}`，该目录被 git ignore。

## Test full：1350 帧三者对比

| 指标 | 旧 AE | AE800-linear | mslatent3 AE | mslatent3 vs 旧 AE |
|---|---:|---:|---:|---:|
| RMSE | 12.851 ± 1.807 K | 7.577 ± 0.795 K | 4.038 ± 1.049 K | -68.58% |
| MAE | 6.236 ± 0.600 K | 4.664 ± 0.437 K | 3.277 ± 1.222 K | -47.45% |
| NMAE | 0.569 ± 0.047 % | 0.427 ± 0.048 % | 0.300 ± 0.114 % | -47.28% |
| PSNR | 40.403 ± 1.179 dB | 44.931 ± 0.884 dB | 50.641 ± 2.236 dB | +25.34% |
| SSIM | 0.9838 ± 0.0021 | 0.9937 ± 0.0007 | 0.9992 ± 0.0001 | +1.56% |
| Gradient MAE | 3.943 ± 0.410 K | 2.400 ± 0.244 K | 0.984 ± 0.095 K | -75.05% |
| IoU @ 1200 K | 0.9640 ± 0.0073 | 0.9749 ± 0.0063 | 0.9800 ± 0.0122 | +1.65% |
| HF energy | 0.36% | 0.54% | 0.62% | GT 0.62% |
| Latent std | 0.2406 | 0.1149 | 0.0283, 0.0187, 0.0715 | - |
| Latent saturation | 0.00% | 0.00% | 0.00%, 0.00%, 0.00% | - |

## Test9 canonical panel 对比

| 模型 | RMSE (K) | MAE (K) | PSNR (dB) | SSIM | GradMAE (K) | IoU1200K |
|---|---:|---:|---:|---:|---:|---:|
| Old AE | 12.406 | 6.104 | 40.71 | 0.9847 | 3.863 | 0.9641 |
| AE800-linear | 7.265 | 4.594 | 45.31 | 0.9938 | 2.344 | 0.9747 |
| mslatent3 AE | 3.976 | 3.351 | 50.65 | 0.9992 | 0.965 | 0.9796 |

## Train / Val / Test 对比

| Split | Frames | 旧 AE RMSE (K) | AE800-linear RMSE (K) | mslatent3 RMSE (K) | 旧 AE SSIM | AE800-linear SSIM | mslatent3 SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 5850 | 12.997 | 7.282 | 3.335 | 0.9834 | 0.9943 | 0.9994 |
| val | 900 | 12.985 | 7.598 | 4.096 | 0.9833 | 0.9935 | 0.9992 |
| test | 1350 | 12.851 | 7.577 | 4.038 | 0.9838 | 0.9937 | 0.9992 |

mslatent3 的 train RMSE 为 **3.33 K**，test 为 **4.04 K**，
存在约 **0.70 K** 的泛化差距；
结合 best epoch 664 和 last val 变差，说明后半程开始轻微过拟合。最终应使用 `best.pt`。

## Per-case 三者对比

| Case | 旧 AE RMSE (K) | AE800-linear RMSE (K) | mslatent3 RMSE (K) | mslatent3 降幅 | 旧 AE SSIM | AE800-linear SSIM | mslatent3 SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1030 | 11.383 | 7.017 | 4.643 | 59.2% | 0.9851 | 0.9940 | 0.9992 |
| T1035 | 11.125 | 7.012 | 4.407 | 60.4% | 0.9857 | 0.9943 | 0.9993 |
| T1040 | 11.326 | 6.979 | 4.127 | 63.6% | 0.9844 | 0.9935 | 0.9991 |
| T1045 | 11.623 | 6.930 | 3.534 | 69.6% | 0.9846 | 0.9939 | 0.9991 |
| T1050 | 12.085 | 7.300 | 3.270 | 72.9% | 0.9849 | 0.9939 | 0.9992 |
| T1055 | 13.116 | 7.776 | 4.368 | 66.7% | 0.9836 | 0.9935 | 0.9991 |
| T1060 | 13.870 | 8.103 | 4.329 | 68.8% | 0.9834 | 0.9938 | 0.9993 |
| T1070 | 14.909 | 8.263 | 3.873 | 74.0% | 0.9824 | 0.9932 | 0.9992 |
| T1080 | 16.227 | 8.814 | 3.788 | 76.7% | 0.9799 | 0.9927 | 0.9991 |

![Per-case test RMSE: three models](./figures/fig_ae_compare_three_per_case.png)

## 视觉对比

4 个 test9 case：T1030、T1050、T1070、T1080，中层切片、frame 185。
误差图使用同一色标，并裁剪到 99.5 百分位以避免极值洗掉细节。

![Three autoencoders comparison](./figures/fig_ae_compare_three_samples.png)

## 训练曲线

![AE training curves](./figures/fig_ae_compare_training_curves.png)

## 复现命令

```bash
DATA=dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256

python -u eval_autoencoder.py \
  --ckpt weights/EnDecoder_new.ckpt \
  --data-root "$DATA" --split test --panel all --device cuda \
  --out-dir outputs/ae_compare/old_test_full --no-preview

python -u eval_autoencoder.py \
  --ckpt weights/autoencoder_best_ep791.pt \
  --data-root "$DATA" --split test --panel all --device cuda \
  --out-dir outputs/ae_compare/new_test_full --no-preview

python -u eval_autoencoder.py \
  --ckpt outputs/flamediff_mslatent3/autoencoder/best.pt \
  --data-root "$DATA" --split test --panel all --device cuda \
  --out-dir outputs/ae_compare/mslatent3_test_full --no-preview
```

test9、val、train 仅需替换 `--split`、`--panel` 和 `--out-dir`。

## 建议

- 阶段二使用 mslatent3 的 `outputs/flamediff_mslatent3/autoencoder/best.pt`。
- 不要使用 mslatent3 的 `last.pt`；最后 100+ epoch 的 val MSE 明显变差。
- 如果要在仓库/Release 中共享 mslatent3 AE，建议同样用 Git LFS 上传
  `outputs/flamediff_mslatent3/autoencoder/best.pt`，当前报告里仍是本地路径。
