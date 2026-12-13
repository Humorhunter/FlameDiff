# AE800-linear best vs 旧 AE 测试对比

日期：2026-12-13  
测试数据：`dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256`  
主要评测集：test split，帧范围 `[170, 200)`，45 个序列 × 30 帧 = **1350 帧**  
辅助评测集：test9 canonical panel（9 个 case 的中层切片、中间帧）

## 结论

- **AE800-linear best（epoch 791）明显优于旧 AE**：test full RMSE 从 **12.85 K** 降到 **7.58 K**，降低 **41.0%**。
- PSNR 从 **40.40 dB** 提升到 **44.93 dB**；SSIM 从 **0.9838** 提升到 **0.9937**。
- 梯度误差 GradMAE 从 **3.94 K** 降到 **2.40 K**；IoU@1200 K 从 **0.9640** 提升到 **0.9749**。
- 高频能量更接近 GT：旧 AE **0.36%**，AE800-linear **0.54%**，GT **0.62%**。
- 9 个 case 全部提升，RMSE 降幅约 **37%–46%**。
- **没有过拟合迹象**：AE800-linear 的 train/val/test RMSE 分别为 **7.28 / 7.60 / 7.58 K**，三者非常接近。
- best checkpoint 是 epoch **791/800**，val MSE **3.1436e-05**；last val MSE **3.2044e-05**，最后阶段没有明显过拟合。

## 模型与评测设置

| 项目 | 旧 AE | AE800-linear |
|---|---|---|
| checkpoint | `weights/EnDecoder_new.ckpt` | `weights/autoencoder_best_ep791.pt` (Git LFS) |
| 架构 | legacy `AutoEnDecoder` | legacy `AutoEnDecoder` |
| latent / output activation | tanh / relu | linear / linear |
| 训练轮数 | 旧阶段一 ckpt（epoch 39） | 791/800 best |
| 归一化来源 | global all frames | checkpoint / train ranges |
| T 范围 | [304.4445, 1638.0281] K | [304.4445, 1634.2104] K |

说明：

- 两个模型都按各自的训练归一化范围反归一化到物理温度后计算 RMSE/MAE/GradMAE/IoU。
- PSNR 和 SSIM 在 normalized `[0,1]` 域计算。
- 旧 AE 和 AE800-linear 的 latent activation 不同；AE800-linear 的 latent std 较低，但阶段二 `FlameAgent` 会在训练 latent 上重新做逐通道 N(0,1) 标准化，因此不影响阶段二。
- 原始评测结果在 `outputs/ae_compare/`，该目录被 git ignore。
- AE800-linear best 已用 Git LFS 上传到 `weights/autoencoder_best_ep791.pt`。

## Test full：1350 帧对比

| 指标 | 旧 AE | AE800-linear best | 变化 |
|---|---:|---:|---:|
| RMSE | 12.851 ± 1.807 K | 7.577 ± 0.795 K | -41.04% |
| MAE | 6.236 ± 0.600 K | 4.664 ± 0.437 K | -25.21% |
| NMAE | 0.569 ± 0.047 % | 0.427 ± 0.048 % | -24.99% |
| PSNR | 40.403 ± 1.179 | 44.931 ± 0.884 | +4.53 dB |
| SSIM | 0.9838 ± 0.0021 | 0.9937 ± 0.0007 | +0.0099 |
| Gradient MAE | 3.943 ± 0.410 K | 2.400 ± 0.244 K | -39.14% |
| IoU @ 1200 K | 0.9640 ± 0.0073 | 0.9749 ± 0.0063 | +0.0109 |
| HF energy | 0.36% | 0.54% | GT 0.62% |
| Latent std | 0.2406 | 0.1149 | -52.26% |
| Latent saturation | 0.00% | 0.00% | - |

## Test9 canonical panel 对比

| 模型 | RMSE (K) | MAE (K) | PSNR (dB) | SSIM | GradMAE (K) | IoU1200K |
|---|---:|---:|---:|---:|---:|---:|
| 旧 AE | 12.406 | 6.104 | 40.71 | 0.9847 | 3.863 | 0.9641 |
| AE800-linear best | 7.265 | 4.594 | 45.31 | 0.9938 | 2.344 | 0.9747 |

## Train / Val / Test 对比

| Split | Frames | 旧 AE RMSE (K) | AE800-linear RMSE (K) | 旧 AE SSIM | AE800-linear SSIM |
|---|---:|---:|---:|---:|---:|
| train | 5850 | 12.997 | 7.282 | 0.9834 | 0.9943 |
| val | 900 | 12.985 | 7.598 | 0.9833 | 0.9935 |
| test | 1350 | 12.851 | 7.577 | 0.9838 | 0.9937 |

AE800-linear 的 test 与 val 基本一致，train 也只低约 0.32 K，属于正常泛化，不是过拟合。

## Per-case 对比

| Case | 旧 AE RMSE (K) | AE800-linear RMSE (K) | RMSE 降幅 | 旧 AE SSIM | AE800-linear SSIM |
|---|---:|---:|---:|---:|---:|
| T1030 | 11.383 | 7.017 | 38.4% | 0.9851 | 0.9940 |
| T1035 | 11.125 | 7.012 | 37.0% | 0.9857 | 0.9943 |
| T1040 | 11.326 | 6.979 | 38.4% | 0.9844 | 0.9935 |
| T1045 | 11.623 | 6.930 | 40.4% | 0.9846 | 0.9939 |
| T1050 | 12.085 | 7.300 | 39.6% | 0.9849 | 0.9939 |
| T1055 | 13.116 | 7.776 | 40.7% | 0.9836 | 0.9935 |
| T1060 | 13.870 | 8.103 | 41.6% | 0.9834 | 0.9938 |
| T1070 | 14.909 | 8.263 | 44.6% | 0.9824 | 0.9932 |
| T1080 | 16.227 | 8.814 | 45.7% | 0.9799 | 0.9927 |

![Per-case test RMSE](./figures/fig_ae800_linear_vs_old_per_case.png)

## 视觉对比

4 个 test9 case：T1030、T1050、T1070、T1080，中层切片、frame 185。  
误差图使用同一色标，并裁剪到 99.5 百分位以避免极值洗掉细节。

![AE800-linear vs old AE samples](./figures/fig_ae800_linear_vs_old_samples.png)

## 训练曲线

![AE800-linear training curve](./figures/fig_ae800_linear_training_curve.png)

## 复现命令

```bash
python -u eval_autoencoder.py \
  --ckpt weights/EnDecoder_new.ckpt \
  --data-root dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256 \
  --split test --panel all --device cuda --batch-size 32 \
  --out-dir outputs/ae_compare/old_test_full --no-preview

python -u eval_autoencoder.py \
  --ckpt weights/autoencoder_best_ep791.pt \
  --data-root dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256 \
  --split test --panel all --device cuda --batch-size 32 \
  --out-dir outputs/ae_compare/new_test_full --no-preview
```

test9、val、train 仅需替换 `--split`、`--panel` 和 `--out-dir`。

## 建议

- 阶段二使用 `weights/autoencoder_best_ep791.pt`。
- 不建议使用 `last.pt`；虽然差距很小，但 `best.pt` 是 val MSE 最优。
- 当前 AE 的 T 重建已优于旧 AE，建议直接进入阶段二训练，不再继续把 AE 从 800 轮往上堆。
