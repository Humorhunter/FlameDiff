# 湍流火焰场多物理量重建与超分辨率：阶段进度（2026-12-03）

这周主要实现 温度场，2x-16x超分辨率的重建（待完善）

## 1. 实验结果

![](./figures/fig1_T_sr_2x_16x_compare.png)

具体训练数据与结果比对（待补充）

## 2. 架构原理

![](./illustrations/01_flamediff_v1_overall.png)

![](./illustrations/02_vitdecoder_architecture.png)

![](./illustrations/03_v1_vs_v2_architecture_training.png)

![](./illustrations/04_posterior_sampling_dps_mmps.png)

![](./illustrations/05_unet_and_three_paradigms.png)