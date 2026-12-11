# 计划：3 级多尺度 Latent 联合扩散

> 分支：`feature/3level-multiscale-latent-joint-diffusion`  
> 范围：只实现 3 级多尺度 latent 联合扩散。残差 base + diffusion（原计划 B）不在此分支实现。  
> 前提：AE 重建是主要误差来源之一；不直接给 AE 加普通 skip，而是把多尺度信息变成可生成变量。

---

## 1. 目标

把当前单级 AE：

```text
x (192×256) → Encoder → z (48×64) → Decoder → x̂
```

改成 3 级 latent：

```text
x
├─► z1 (12×16)   全局形态
├─► z2 (24×32)   中等结构
└─► z3 (48×64)   细节
```

解码：

$$
\hat{x}=D(z_1,z_2,z_3)
$$

关键点：

- 三个阶段都由扩散生成，推理时不需要从真实 `x` 取 encoder skip。
- 只用一个去噪器联合建模三级 latent，不做级联扩散。
- `A` 与 DPS/MMPS 后验采样保持不变。

---

## 2. 联合 latent 的定义

三级 latent 在通道维对齐到 `48×64`：

$$
z_{joint}=\operatorname{concat}(\operatorname{up}(z_1),\operatorname{up}(z_2),z_3)
$$

形状：

```text
z1:      (B, C, 12, 16)
z2:      (B, C, 24, 32)
z3:      (B, C, 48, 64)
z_joint: (B, 3C, 48, 64)
```

其中 `C = autoencoder.latent_channels` 是**每一级**的通道数。  
扩散模型看到的 `in_channels` 是 `3C`。

---

## 3. 代码框架改动

### 3.1 `model/EnDeCoder.py`

新增：

- `MultiScaleLatentEncoder`
  - 输入 `(B, in_channels, 192, 256)`。
  - 输出 `z1 (B,C,12,16)`、`z2 (B,C,24,32)`、`z3 (B,C,48,64)`。
  - `forward` 返回对齐后的联合 latent `(B,3C,48,64)`。
- `MultiScaleLatentDecoder`
  - 输入联合 latent `(B,3C,48,64)`。
  - 拆分并恢复到三级，再融合解码到 `(B,in_channels,192,256)`。
- `MultiScaleLatentAutoEnDecoder`
  - `arch="mslatent3"`。
  - `latent_channels` 表示每级通道数。
  - 对外暴露的 `latent_channels` 自动变为 `3C`，供扩散模型读取。
- `build_autoencoder`
  - 新增 `mslatent3` 分支。

编码与解码路径：

```text
x
→ Encoder stem/down1/mid1/down2/mid2 → h3 (c2,48,64) ─► to_z3 → z3 (C,48,64)
  └─► down3 → h2 (c2,24,32) ─► to_z2 → z2 (C,24,32)
        └─► down4 → h1 (c2,12,16) ─► to_z1 → z1 (C,12,16)
→ joint = concat(up(z1), up(z2), z3)   # 3C,48,64
```

解码：

```text
joint (3C,48,64)
→ split via avg_pool2d(4) / avg_pool2d(2) → z1,z2,z3（全像素均匀反传梯度）
→ from_z1/z2/z3 升维至 c2 宽特征通道
→ up(f1)+f2 → fuse2 → h2 (c2,24,32)
→ up(h2)+f3 → fuse3 → h3 (c2,48,64)
→ up1/mid2/up2/refine/out_conv → x̂ (B,in_channels,192,256)
```

### 3.2 `training/FlameAgent.py`

`FlameAgent` 不再直接用 `ae_config["latent_channels"]`，而是读取 AE 模块实际暴露的通道数：

```python
self.latent_channels = self.autoendecoder.latent_channels
```

因此：

- legacy / mscae：`latent_channels = C`；
- mslatent3：`latent_channels = 3C`；
- `ViTDecoder` / `LatentUNet` 的 `in_channels` 自动变成 `3C`；
- latent 标准化、DDPM、`sample_unconditional`、`sample_adap_dps` 都沿用原路径。

### 3.3 `training/EnDecoderAgent.py`

AE checkpoint 增加 `joint_latent_channels`，便于检查：

```text
joint_latent_channels = 3C
```

原有 `ae_config`、`fields`、`field_ranges`、`channel_stats` 保持兼容。

### 3.4 `spatial.py`

- `--ae-arch` 增加 `mslatent3`。
- `mslatent3` 使用 `base_channels` 配置。
- AE 输出层初始化定位到 `model.decoder.out_conv`；`latent_reg` / `latent_tv` 均按原始分辨率三级 `(z1, z2, z3)` 等权计算。

### 3.5 配置

新增 `config/mslatent3_training.yaml`：

```yaml
autoencoder:
  arch: mslatent3
  latent_channels: 1   # 每级通道数；联合 latent 为 3 通道
  base_channels: 48
  latent_activation: linear
  output_activation: linear

diffusion:
  prior_arch: vit        # 也支持 unet
  # in_channels 自动变为 3 * latent_channels
```

### 3.6 测试

`test_uncond_flamediff.py` 增加 `mslatent3` 端到端用例：

- 三级 shape 正确：
  - `z1=(B,C,12,16)`
  - `z2=(B,C,24,32)`
  - `z3=(B,C,48,64)`
- 联合 latent 为 `(B,3C,48,64)`。
- `FlameAgent` 的 latent 通道数为 `3C`。
- unconditional sampling、Adap-DPS、projection 均可运行。

---

## 4. 训练流程

### 4.1 分支

```bash
git switch feature/3level-multiscale-latent-joint-diffusion
```

### 4.2 阶段一：训练 3 级 AE

```bash
python encoder_training.py --config config/mslatent3_training.yaml
```

输出：

```text
outputs/flamediff_mslatent3/autoencoder/best.pt
outputs/flamediff_mslatent3/autoencoder/last.pt
```

检查：

```text
AE 重建误差
z1/z2/z3 的通道与空间尺寸
latent 是否出现数值爆炸或塌缩
```

### 4.3 阶段二：训练联合 latent 扩散

```bash
python vit_training.py --config config/mslatent3_training.yaml
```

自动流程：

1. 加载冻结的 3 级 AE。
2. 对所有训练/验证样本编码成 `z_joint (3C,48,64)`。
3. 对每个联合通道拟合 N(0,1) 标准化。
4. 训练 `ViTDecoder` 或 `LatentUNet` 预测噪声。
5. 保存 EMA 权重与 latent scale。

输出：

```text
outputs/flamediff_mslatent3/prior_vit/best.pt
outputs/flamediff_mslatent3/prior_vit/last.pt
```

使用 U-Net 去噪器时：

```bash
python vit_training.py \
  --config config/mslatent3_training.yaml \
  --set diffusion.prior_arch=unet
```

### 4.4 推理与评测

4× 超分：

```bash
python inference.py \
  --config config/mslatent3_training.yaml \
  --ckpt outputs/flamediff_mslatent3/prior_vit/best.pt \
  --task sr --sr-scale 4 --draws 4
```

8 测点：

```bash
python inference.py \
  --config config/mslatent3_training.yaml \
  --ckpt outputs/flamediff_mslatent3/prior_vit/best.pt \
  --task sensors --draws 4
```

遮挡：

```bash
python inference.py \
  --config config/mslatent3_training.yaml \
  --ckpt outputs/flamediff_mslatent3/prior_vit/best.pt \
  --task inpaint --draws 4
```

无条件采样：

```bash
python inference.py \
  --config config/mslatent3_training.yaml \
  --ckpt outputs/flamediff_mslatent3/prior_vit/best.pt \
  --task uncond --num 4
```

推理时：

```text
z_joint,T ~ N(0,I)
→ DDPM/Adap-DPS 去噪
→ z_joint,0
→ Decoder 拆分 z1,z2,z3 并融合
→ x̂
→ A(x̂) 与 y 做 DPS/projection
```

### 4.5 继续训练

```bash
python vit_training.py \
  --config config/mslatent3_training.yaml \
  --resume outputs/flamediff_mslatent3/prior_vit/best.pt
```

---

## 5. 重要限制

- **旧 checkpoint 不兼容**：单级 AE 与 3 级 AE 的 `state_dict` 不同，必须重新训练阶段一和阶段二。
- **联合 latent 通道数变为 `3C`**：扩散模型输入更大，显存和训练时间会增加。
- **`latent_channels` 语义变化**：配置里是每级通道数，不是联合通道数。
- **标准化是逐联合通道的**：`latent_mean/std` 长度是 `3C`。
- **多场任务**：若 `fields=["T","OH","HO2"]` 且每级 `C=3`，联合 latent 为 9 通道，需要相应调整显存和 batch size。
- **先验证 AE 重建**：如果 3 级 AE 重建仍不理想，再考虑 VAE/感知损失/更强 encoder，而不是继续堆扩散层。

---

## 6. 验收指标

1. AE 重建：
   - RMSE、SSIM；
   - 高频误差 / 火焰面锐度；
   - 对比单级 AE 是否明显改善。
2. 联合扩散：
   - unconditional 样本质量；
   - 4× 超分、8 测点、遮挡的 RMSE / NMAE；
   - `A(x̂)` 与 `y` 的观测一致性。
3. 多样性：
   - 不同 seed 的样本差异；
   - 是否仍能覆盖合理的小尺度结构。
4. 成本：
   - 训练显存；
   - 采样时间；
   - 联合 latent 通道数增加带来的实际开销。

---

## 7. 一句话总结

> 本分支把 AE 的单一 `z` 改成 `z1/z2/z3` 三级 latent，再用一个扩散模型联合建模 `concat(up(z1),up(z2),z3)`；推理时三级 latent 全部由先验生成，`A` 与 DPS/MMPS 不变。
