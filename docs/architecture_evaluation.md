# FlameDiff 架构评估：AE + Diffusion、DiT/ViT 与替代方案

> 基于 `docs/origin_architecture.md`，从 FlameDiff 的整体任务角度评估现有 AE + latent diffusion 架构，并讨论 DiT、ViT 和其他更直接的技术是否适用。

---

## 0. 结论先行

> **AE + latent diffusion 不是“落后架构”，它对 FlameDiff 这种“稀疏观测、病态反问题、多解、高分辨率物理场”是合理的。**  
> 当前主要瓶颈不一定在 backbone，而在 AE 信息损失、条件注入方式、采样慢、缺少物理/时序约束、评测口径。  
> DiT/ViT、flow matching、U-Net、GAN、INR 都可以试，但它们是不同层次的替换，不是“换个流行名字就更好”。

FlameDiff 的任务本质：

- 给少量测点或低分观测；
- 生成完整二维湍流火焰场；
- 同一个观测对应很多合理场；
- 所以需要生成先验，而不是只做点预测。

---

## 1. 从 FlameDiff 任务看，这套架构的优缺点

### 1.1 优点

| 方面 | 评价 |
|---|---|
| 潜空间压缩 | `192×256` 直接做注意力要 49152 个 token；压到 `48×64` 后只有 3072 个位置，Transformer 瓶颈再降到 192 个 token，计算可行。 |
| CNN + Transformer | CNN 管局部纹理和细节，Transformer 管长程结构，适合湍流的“大尺度形态 + 小尺度褶皱”。 |
| 跳连接 | 把浅层高分辨率特征送到解码端，缓解 Transformer 瓶颈抹平细节。 |
| 两阶段训练 | AE 先学压缩/重建，扩散再学分布；冻结 AE 降低阶段二显存和参数量，训练稳定。 |
| 生成能力 | 输出的是条件分布，不是单一均值；可多次采样，保留高频结构，比纯回归更不容易糊。 |
| 新框架扩展性 | 改成“无条件先验 + 观测算子 A + 后验采样”后，一套权重可覆盖测点、遮挡、超分、跨场。 |

这些设计动机在 `docs/origin_architecture.md:821-839` 有明确说明。

### 1.2 缺点

| 方面 | 问题 |
|---|---|
| AE 是确定性的 | 没有 KL 正则，latent 不一定接近高斯；重建误差会成为生成精度上限。见 `docs/origin_architecture.md:865`。 |
| 信息损失 | `192×256 → 48×64` 压缩 16 倍，细小火焰褶皱和高温梯度可能丢失。 |
| 两阶段误差传播 | AE 冻结后，扩散只能在这个 latent 里学；AE 的重建缺陷无法被扩散修正。 |
| 条件注入较弱 | 原版只是把 8 个传感器值编码成 token 拼接，传感器位置/数量固定；换测点要重训。见 `:861-862`。 |
| 采样慢 | 1000 步 DDPM 很慢，验证时还要对多个样本完整采样。见 `:867`。 |
| 物理约束弱 | 损失只有噪声 MSE，没有质量、动量、能量守恒或边界条件；视觉合理不等于物理一致。见 `:872-873`。 |
| 单场、单帧 | 原版只生成 `T`，没有联合 `OH/HO2`，也没有时间连续性。见 `:874-875`。 |
| 评测偏像素 | RMSE/SSIM 不能完全反映火焰面锐度、高频能量和物理一致性。 |

---

## 2. 能不能用 DiT / ViT？

能，但要分清它们替换的是什么。

### 2.1 ViT

当前 `ViTDecoder` 其实已经是“CNN + ViT 混合”：

```text
CNN 下采样 → 192 个 image tokens + 8 个 sensor tokens
→ 8 层 Transformer → CNN 上采样 + 跳连接
```

所以不是“没用 ViT”，而是**只在瓶颈用了 ViT**。

- 直接在 `192×256` 上做 full ViT：`49152` 个 token，太贵。
- 在 `48×64` latent 上做 full ViT：`3072` 个 token，可行但偏重。
- 对 FlameDiff 这种小数据、强局部结构任务，**CNN + Transformer 混合通常比纯 ViT 更稳**。
- 可以试 Swin、ConvNeXt、U-ViT、混合 CNN-Transformer，但不建议一上来就把 CNN 全删掉。

### 2.2 DiT

DiT 适合替换**去噪网络 backbone**，不是替换整个反问题框架。

可行方式：

```text
AE 保留：x → z (48×64)
DiT：patchify z → Transformer blocks → 预测噪声
观测：仍然用 A + DPS/MMPS 或条件注入
```

注意：

- DiT 在 latent 上做比较合理，patch size 2 或 4：
  - patch 2：`24×32 = 768` tokens；
  - patch 4：`12×16 = 192` tokens。
- 时间/条件用 adaLN-Zero、cross-attention 或 token 拼接。
- DiT 更吃数据量和算力；当前只有 9 个工况、9000 帧，DiT 不一定比现有 CNN+ViT 明显更好，甚至可能更难训。
- DiT 不解决 `A`、后验采样、物理约束、时序问题；它只是换个 denoiser。

**建议**：如果你要试 DiT，先保留 AE 和现有 A/DPS，只把 `ViTDecoder` 换成 latent DiT，做同算力、同采样步数对比，不要同时改太多变量。

---

## 3. 更直接的技术，哪些值得试？

| 技术 | 适合什么 | 主要问题 |
|---|---|---|
| 监督 U-Net / ConvNeXt | 固定任务、追求速度和像素精度 | 输出偏均值、易糊、无不确定性、换任务重训 |
| GAN / pix2pix | 要锐利、快速生成 | 训练不稳定、模式坍塌、没有后验采样 |
| Flow matching / rectified flow | 替代 DDPM，采样更快、训练更简单 | 仍需调参；物理约束同样要另加 |
| Consistency model / 蒸馏 | 少步甚至一步采样 | 有质量损失；训练流程更复杂 |
| VAE / VQGAN / 感知损失 AE | 改善 latent 质量和重建细节 | VQ 可能引入量化误差；VAE 可能模糊 |
| INR / 神经场 | 任意传感器位置、连续分辨率 | 高频湍流难学，训练慢 |
| FNO / DeepONet | 学 PDE 算子、正问题代理 | 不是直接的稀疏反演；需要动力学/数据 |
| 数据同化 / Kalman / 4D-Var | 有时序动力学模型时 | 需要可靠的演化模型；高维协方差难估 |
| 视频扩散 / 自回归 Transformer | 时序火焰场 | 数据、算力、时序一致性要求更高 |

建议优先尝试：

1. **强 U-Net / ConvNeXt 回归 baseline**：确认扩散到底比直接回归好多少。
2. **更好的 AE**：VAE、感知损失、多尺度 AE，先看重建上限。
3. **更快采样**：DDIM、DPM-Solver、flow matching，把 1000 步降到几十步。
4. **更强条件注入**：cross-attention / FiLM / Set Transformer，支持任意数量测点。
5. **再考虑 DiT**：在 latent 上替换 denoiser，做公平对比。
6. **物理/时序**：PDE 残差、边界条件、多场耦合、视频扩散。

---

## 4. 我的总体判断

- **AE + latent diffusion 值得保留**：它适合“病态、多解、需要生成先验”的 FlameDiff 任务。
- **当前版本更像强 baseline，不是终点**：主要提升空间在 AE 质量、条件注入、采样速度、物理约束和多场/时序。
- **DiT/ViT 可以用，但不是第一优先级**：现有 CNN+ViT 混合对湍流场是合理的；DiT 更适合在数据量更大、算力更足时做 backbone scaling。
- **更直接的技术也值得做 baseline**：U-Net/ConvNeXt、GAN、flow matching、INR 各有适用场景，不能只看“流不流行”。
- **最重要的不是换架构，而是明确目标**：你要的是像素精度、火焰面锐度、物理一致性、跨工况泛化、采样速度，还是不确定性？目标不同，架构选择完全不同。

---

## 5. 一句话总结

```text
AE + latent diffusion：适合当前任务，是强 baseline。
ViT：已经在瓶颈用了，纯 ViT 不一定更好。
DiT：可以作为 latent denoiser 替换，但受数据/算力限制，不是第一优先级。
直接方法：U-Net/ConvNeXt、flow matching、GAN、INR 都值得做对照。
真正优先：更好的 AE、更快的采样、更强的条件注入、物理/时序约束。
```
