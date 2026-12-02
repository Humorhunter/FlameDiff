# FlameDiff 周报（2026-12-02）：最新版本进展与多倍率超分对比

> 统计窗口：**2026-11-27 至 2026-12-02**。  
> 11 月 26 日及之前的内容作为已汇报版本，本文只在与本周版本对比时引用，不再重复展开。  
> 数据口径：第 5 节旧基线为 `test9`、9 个工况、中值切片、测试帧 `[170,200)`、4 次采样均值；第 4.5 / 6 节新图为 `T1050` 单帧示例（frame 185），不能与旧表直接混算。

---

## 0. 本周一句话

本周的主要进展不是继续堆叠三场实验，而是把 FlameDiff 收敛成一套**可复现的统一训练/推理代码库**，并补上最新版本的可视化结果：

- 11/28 合并独立 DPS 工具包；
- 11/29 发布 `v1.0-uncond-T-best`：统一无条件 T 模型训练流程，原生 `Adap-DPS`，支持 **2× / 4× / 8× / 16× 超分**；
- 11/30 在 README 中挂出预训练权重，并给 `vit_training.py` 增加 `--resume`；
- 12/02 补充三张温度场对比图：`2×–16×` 超分、8 测点多工况、单权重六任务；
- 当前默认主线是 **T-only canonical pipeline**；三场 `(T, OH, HO2)` 仍是 11/26 已汇报的 v3 实验版本。

一句话对比：**v3 证明三场多任务可行，v1.0 把 T-only 主线做统一、做可复现，并扩到 2×–16×。**

---

## 1. 11/27 之后的 Git 记录

| 日期 | Commit | 内容 | 影响 |
|---|---|---|---|
| 11/27 | `df420cc` | Add final FlameDiff checkpoint (epoch 3299) via Git LFS | 归档最终 3299 轮 T 模型权重，独立于最新代码主线 |
| 11/28 | `4cedd35` | Merge PR #1 from `add-dps-pack` | 合入独立 DPS 重建工具包 |
| 11/29 | `72e4185` | Establish canonical unconditional FlameDiff training pipeline with native Adap-DPS and 2x-16x SR support | **本周核心提交**：统一训练/推理、原生 Adap-DPS、2×–16× 超分 |
| 11/30 | `ba4f77c` | Link `v1.0-uncond-T-best` pretrained checkpoints in README and add `--resume` to `vit_training.py` | 发布权重入口，补齐断点续训 |
| 12/02 | `66caafe` | Add temperature-field visual comparison figures to `reports/figures` and README | **补图**：2×–16× SR、8 测点多工况、单权重六任务 |

标签与远端：

```text
v1.0-uncond-T-best  ->  72e4185
origin/main         ->  66caafe
```

---

## 2. 最新版本做了什么

### 2.1 统一训练流程

`v1.0-uncond-T-best` 把原先分散的实验脚本收敛成一条 canonical pipeline：

| 阶段 | 文件 | 变化 |
|---|---|---|
| 配置 | `config/default_training.yaml` | 单一配置源：数据通道、时间划分、AE/先验结构、Adap-DPS 默认参数 |
| 数据 | `dataset.py` | 严格时间隔离 `[0,130)` / `[140,160)` / `[170,200)`；按通道加载；只用训练集统计归一化 |
| Stage 1 | `encoder_training.py`、`training/EnDecoderAgent.py` | 纯 PyTorch AE 训练；MSE + 梯度 L1 + latent 正则；支持 MSCAE |
| Stage 2 | `vit_training.py`、`training/FlameAgent.py` | 无条件扩散先验；潜变量标准化到 `N(0,1)`；余弦 DDPM；EMA；原生 `sample_adap_dps()` |
| 推理 | `inference.py` | 原生 Adap-DPS；支持 `uncond / sr / sensors / inpaint`；SR 支持 2×–16× |
| 基线 | `train_eval_sr_multiscale_unet.py` | 每个倍率单独训练监督 U-Net，作为 2×–16× 超分对照 |
| 测试 | `test_uncond_flamediff.py`、`test_spatial_mmps.py` | 30 项端到端/数学一致性测试 |

### 2.2 模型与采样

最新版本的关键词：

- **无条件先验**：`ViTDecoder(num_feats=0)`，不再硬编码 8 个传感器；
- **潜变量标准化**：每个通道单独做 `N(0,1)` 标准化，适配 Adap-DPS；
- **余弦 DDPM + EMA**：训练更稳定，采样权重更干净；
- **原生 Adap-DPS**：引导逻辑直接进入 `FlameAgent` 和 `inference.py`，不再依赖单独的 MMPS 实验脚本；
- **多倍率超分**：`--sr-scale 2 / 4 / 8 / 16`；
- **纯 PyTorch**：训练/推理不再依赖 Lightning，环境更轻。

### 2.3 已发布权重

Release `v1.0-uncond-T-best` 提供：

```text
flamediff_uncond_T_prior_vit_best_ep136.pt
autoencoder_best_ep80.pt
ep1250.pt
```

对应 T-only 无条件先验、Stage-1 autoencoder，以及训练过程权重。

### 2.4 本周的能力边界

需要明确：

- 最新主线默认是 **单通道 T**；
- 三场 `(T, OH, HO2)`、跨场反演仍是 11/26 已汇报的 v3 结果；
- 最新版本已经支持 2×/4×/8×/16×，并已有 `T1050` 单帧可视化读数；
- 仓库中还没有这四档在 `test9` 上的完整均值表，因此本周不把新图读数与旧 `test9` 表混算；
- 本周对比以**流程、能力、单帧可视化**为主，旧 4× 三场表仅作参照。

---

## 3. 与 11/26 已汇报版本对比

| 维度 | 11/26 v3（已汇报） | 12/02 v1.0（本周） |
|---|---|---|
| 物理场 | `T, OH, HO2` 三场 | 默认 `T` 单场 |
| 超分倍率 | 4× | **2× / 4× / 8× / 16×** |
| 任务 | 8 测点、遮挡、4× 超分、跨场反演 | 无条件生成、8 测点、遮挡、多倍率超分 |
| 引导方式 | `Adap-W-MMPS` + `Adap-DPS`，独立 CLI | **原生 Adap-DPS**，进入核心 Agent 和推理脚本 |
| 训练框架 | 实验脚本 + Lightning/独立流程混合 | **纯 PyTorch canonical pipeline** |
| 数据加载 | 实验脚本内维护 | 统一 `dataset.py`，严格时间隔离、按通道加载 |
| 权重 | `prior3.pt` 等实验权重 | Release `v1.0-uncond-T-best` 三件套 |
| 复现入口 | `spatial_mmps_reconstruct.py` | `encoder_training.py` → `vit_training.py` → `inference.py` |
| 数值结果 | `test9` 三场 4× 完整表 | 已有 `T1050` 单帧 2×–16× 对比图；`test9` 全量待补 |

一句话：

- **v3 解决“三场、多任务、跨场反演能不能做”**；
- **v1.0 解决“主线代码能不能统一、能不能复现、能不能扩到多倍率”**。

两者是互补关系，不是简单替代。

---

## 4. 本周重点：多倍率超分

### 4.1 统一观测算子

超分倍率通过同一个观测算子控制：

```python
SpatialObservation("sr", sr_scale=scale)
```

`scale` 可取 `2 / 4 / 8 / 16`，对应不同的 block-average 下采样倍率。

### 4.2 推理入口

```bash
# 2× 超分
python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt \
  --task sr --sr-scale 2 --draws 4

# 4× 超分
python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt \
  --task sr --sr-scale 4 --draws 4

# 8× 超分
python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt \
  --task sr --sr-scale 8 --draws 4

# 16× 超分
python inference.py --ckpt outputs/flamediff_uncond/prior_vit/best.pt \
  --task sr --sr-scale 16 --draws 4
```

### 4.3 监督 U-Net 多倍率基线

```bash
python train_eval_sr_multiscale_unet.py \
  --data-root ../H2_Tco_jet_flames_3fields \
  --out-dir outputs/sr_unet_2x_16x \
  --scales 2,4,8,16 \
  --epochs 30
```

输出：

```text
unet_sr_2x.pt
unet_sr_4x.pt
unet_sr_8x.pt
unet_sr_16x.pt
unet_sr_2x_16x_test9.json
unet_sr_2x_16x_test9_fields.npz
```

### 4.4 评价指标

`inference.py` 和 U-Net 基线统一报告：

- RMSE [K]
- MAE [K]
- NMAE [%]
- SSIM
- 1200 K IoU（`T`）
- HF% 高频能量占比
- 单帧耗时

### 4.5 最新图内读数（`T1050` 单帧）

以下数字直接取自 12/02 新增图，**不是 `test9` 全量均值**。

#### 4.5.1 2×–16× 超分

表中每格为 `RMSE [K]（NMAE %）`：

| 倍率 | Bicubic | 监督 U-Net | 原版 `ep3299 + DPS` | 新版 `best_ep136 + Adap-DPS` |
|---:|---:|---:|---:|---:|
| 2× | 5.2（0.18%） | **3.6（0.14%）** | 6.4（0.26%） | 5.4（0.23%） |
| 4× | 14.4（0.53%） | **7.5（0.30%）** | 12.0（0.50%） | 10.0（0.42%） |
| 8× | 31.8（1.29%） | **24.1（0.87%）** | 27.6（0.99%） | 25.6（1.03%） |
| 16× | 69.4（3.11%） | **43.4（1.83%）** | 46.5（1.87%） | 43.8（1.94%） |

读图结论：

- 2×–8× 上，监督 U-Net 仍最低；
- 16× 上，新版 `best_ep136 + Adap-DPS` 已基本追平监督 U-Net（43.8 K vs 43.4 K）；
- 新版 `best_ep136` 相比原版 `ep3299` 在四档上都更低，且图中标注新版无泄漏、单模型覆盖全部倍率。

#### 4.5.2 8 测点多工况

表中为 4 个工况的 `T` RMSE [K]，最后一列为 4 工况均值：

| 方法 | `T1030` | `T1050` | `T1060` | `T1070` | 均值 |
|---|---:|---:|---:|---:|---:|
| 原版复现 `ep54`（20 步） | 117.6 | 80.4 | 145.4 | 154.0 | 105.0 |
| 原版 `ep3299`（DDPM1000 d4） | 65.9 | 60.2 | 79.2 | 82.4 | 74.2 |
| 新版 `best_ep136 + Adap-DPS` | 67.6 | 69.7 | 75.1 | 81.7 | 76.8 |
| 新版 `ep1250 + Adap-DPS` | 66.8 | 61.5 | 73.1 | 71.1 | **72.4** |

读图结论：

- 新版 `ep1250 + Adap-DPS` 的 4 工况均值最低：**72.4 K**；
- 相比原版复现 `ep54` 的 105.0 K，误差明显下降；
- 图中标注原版 `ep3299` 有泄漏；新版 `best_ep136` / `ep1250` 为无泄漏结果，因此不能只看单列数值，需结合泄漏标记理解。

#### 4.5.3 单权重 `best_ep136` 六任务

`T1050`，同一个 `best_ep136.pt`，零重训：

| 任务 | 单次采样 | 4 次采样均值 |
|---|---:|---:|
| 4× 超分 | 11.0 K（0.46%） | **10.0 K（0.42%）** |
| 8× 超分 | 29.4 K（1.20%） | **25.6 K（1.03%）** |
| 16× 超分 | 52.9 K（2.28%） | **43.8 K（1.94%）** |
| 8 测点（无噪声） | 91.8 K（3.82%） | **69.7 K（3.29%）** |
| 8 测点（30% 噪声） | 90.9 K（4.53%） | **83.6 K（4.18%）** |
| 中心遮挡 25% | 128.9 K（7.06%） | **105.5 K（5.69%）** |

读图结论：

- 单个权重即可覆盖超分、稀疏测点、噪声、遮挡；
- 4 次采样均值稳定优于单次采样；
- 16× 与 8 测点仍是误差最高的任务，也是下一步最值得补强的方向。

---

## 5. 已汇报的 4× 基线（仅作对照）

以下数字来自 11/26 已汇报的三场 4× 超分实验，不是本周新增结果；放在这里是为了给本周 2×–16× 新结果提供参照。

| 方法 | `T` RMSE [K] | `OH` NMAE | `HO2` NMAE | 说明 |
|---|---:|---:|---:|---|
| Bicubic | 15.10 | 11.5% | 20.1% | 传统插值基线 |
| v2/v3 MMPS | 11.63 | 8.5% | 14.2% | 三场低分图 → 三场高分辨率 |
| 监督 U-Net | **8.16** | **5.0%** | **8.0%** | 每个任务单独训练，不能跨场 |

对照结论：

- 三场 4× 超分上，v2/v3 MMPS 已明显优于 Bicubic；
- 监督 U-Net 像素误差最低，但需要 per-task 训练；
- 本周新版 T-only 4× 单帧为 **10.0 K**（`best_ep136 + Adap-DPS`，4 次采样均值），与上表 `test9` 三场均值口径不同，不能直接判定优劣；正式对比仍需同口径重跑。

---

## 6. 最新版本展示图

### 6.1 2×–16× 超分对比

![2×–16× 超分：Bicubic、监督 U-Net、ep3299+DPS、best_ep136+Adap-DPS](figures/fig1_T_sr_2x_16x_compare.png)

*图 1：`T1050` 单帧。`best_ep136 + Adap-DPS` 为无泄漏单模型，覆盖 2×/4×/8×/16×；`ep3299 + DPS` 为原版有泄漏对照。*

### 6.2 8 测点多工况对比

![8 测点：T1030、T1050、T1060、T1070 四工况](figures/fig2_T_8sensors_multicase_compare.png)

*图 2：8 测点稀疏重建，四个工况逐列对比原版与新版权重；右侧给出 4 工况均值。*

### 6.3 单权重六任务总览

![单权重 best_ep136 在 T1050 上覆盖六类任务](figures/fig3_T_best_ep136_all_tasks.png)

*图 3：同一个 `best_ep136.pt` 零重训覆盖 4×/8×/16× 超分、8 测点、30% 噪声、25% 中心遮挡。*

---

## 7. 已汇报对照图

![11/26 综合对比：Adap-W-MMPS、Adap-DPS、监督 U-Net、Ridge](figures/fig4_mmps_upgrade_vs_unet3_test9.png)

*图 4（11/26 已汇报）：A/B 为 8 测点 30% 噪声误差；C 为仅观测 `T` 的跨场反演；D 为高频占比。仅用于对照，不再展开。*

---

## 8. 结论与下一步

### 本周结论

1. **最新版本完成主线收敛**：统一配置、数据、AE、先验、推理和测试，代码结构比 v3 更清晰。
2. **超分能力从 4× 扩展到 2×–16×**，并补齐多倍率监督 U-Net 基线。
3. **Adap-DPS 进入核心推理链路**，不再依赖独立实验脚本。
4. **发布可复现权重**，降低复现和交接成本。
5. **最新图给出可读结果**：`T1050` 单帧 4× 达 10.0 K，16× 达 43.8 K；8 测点均值 `ep1250 + Adap-DPS` 为 72.4 K；单权重六任务均可运行。
6. **三场能力仍以 11/26 v3 为准**；最新 T-only 主线和三场实验暂时并行。

### 下一步

1. 把 `T1050` 单帧读数扩展为 `test9` 全量均值，形成 2×/4×/8×/16× 正式表；
2. 统一旧 4× 三场与新 T-only 4× 的评测口径，避免单帧与全量均值混用；
3. 决定是否把三场 `(T, OH, HO2)` 和跨场反演合并进 canonical pipeline；
4. 继续补强 16× 超分与 8 测点，并补齐 8×/16× 的 HF% 高频指标分析。

---

## 9. 口径说明

- 本文只把 11/27 之后的提交视为“本周新增”；11/26 及之前作为已汇报内容。
- 最新版本默认是 T-only；三场结果来自 11/26 v3，不与本周 T-only 结果混算。
- 第 5 节数字是 11/26 已汇报的 4× 三场 `test9` 均值，不是本周新跑结果。
- 第 4.5 / 6 节新图读数来自 `T1050` 单帧（frame 185），不是 `test9` 全量均值；`test9` 正式多倍率表仍待补。
- 新图中 `ep3299` 标注为有泄漏；`best_ep136` / `ep1250` 为无泄漏结果，引用数值时需保留该标注。
