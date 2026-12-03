# FlameDiff 原版结构（重点：ViTDecoder）

> 对应 Jinkun Liu 原版 `bd86d2b`。  
> 前三步你已经掌握，下面只保留一句话；重点看 ViTDecoder。

```text
AE：   T ──► Encoder ──► z ──► Decoder ──► T̂
扩散： z0 ──► 加噪 z_t ──► ViTDecoder(z_t, t, s) ──► ε̂
推理： z_T ──► ViTDecoder 反复去噪 ──► z0 ──► Decoder ──► T̂
```

---

## 1. ViTDecoder 左到右结构图

### 1.1 主链

```text
z_t ─► [CNN Enc] ─► [flatten] ─► img tokens ─► [concat] ─► [+pos,+t] ─► [Transformer×8] ─► [drop s] ─► [reshape] ─► (+feat3) ─► [up×2] ─► (+feat2) ─► [conv4] ─► [up×2] ─► (+feat1) ─► [conv5] ─► ε̂
```

### 1.2 条件支路

```text
s ──► [Sensor MLP] ───────────────────────────► [concat]
t ──► [Time MLP] ─────────────────────────────► [+pos,+t]
```

- 8 个传感器值：每个标量单独 `Linear(1→256)`，变成 8 个 token
- 时间步：正弦编码 + MLP，得到 `(B,1,256)`，广播加到所有 token 上

### 1.3 CNN 多尺度特征与跳连接

```text
[CNN Enc] ─┬─ feat1 (B,128,48,64) ──────────────────────────────────────────────► (+feat1)
           ├─ feat2 (B,256,24,32) ──────────────────────────────► (+feat2)
           └─ feat3 (B,256,12,16) ──────────────► (+feat3)
```

三个跳连接都是**加法**，不是 concat：

1. `+feat3`：`12×16`，同尺度深层特征
2. `+feat2`：上采样到 `24×32` 后加入中层特征
3. `+feat1`：上采样到 `48×64` 后加入浅层高分辨率特征

### 1.4 完整横向展开

```text
z_t (B,1,48,64)
  │
  ▼
┌──────────────┐
│ CNN Encoder  │──► feat1 (B,128,48,64) ─────────────────────────────────────────────┐
│              │──► feat2 (B,256,24,32) ─────────────────────────────┐               │
│ 48×64→24×32  │──► feat3 (B,256,12×16) ─────────────┐               │               │
│ 24×32→12×16  │                                     │               │               │
└──────────────┘                                     │               │               │
  │                                                  │               │               │
  ▼                                                  │               │               │
[flatten] ─► image tokens (B,192,256) ─┐             │               │               │
                                       │             │               │               │
s (B,8) ─► [Sensor MLP] ─► (B,8,256) ──┼─► [concat] │               │               │
                                       │      │      │               │               │
t (B,1) ─► [Time MLP] ─► (B,1,256) ────┴──────┼──────┼───────────────┼───────────────┘
                                              ▼      │               │
                                     tokens (B,200,256)              │
                                              │      │               │
                                              ▼      │               │
                                      + pos_embed    │               │
                                      + t_embed      │               │
                                              │      │               │
                                              ▼      │               │
                                   [Transformer×8]   │               │
                                              │      │               │
                                              ▼      │               │
                                   tokens (B,200,256)│               │
                                              │      │               │
                                              ▼      │               │
                                   drop 8 sensor tokens              │
                                              │      │               │
                                              ▼      │               │
                                   image tokens (B,192,256)          │
                                              │      │               │
                                              ▼      │               │
                                   reshape (B,256,12,16)             │
                                              │      │               │
                                              ▼      │               │
                                        + feat3 ◄────┘               │
                                              │                      │
                                              ▼                      │
                                      up×2 (B,256,24,32)             │
                                              │                      │
                                              ▼                      │
                                        + feat2 ◄────────────────────┘
                                              │
                                              ▼
                                      conv4 (B,128,24,32)
                                              │
                                              ▼
                                      up×2 (B,128,48,64)
                                              │
                                              ▼
                                        + feat1 ◄────────────────────────────────────┘
                                              │
                                              ▼
                                      conv5 (B,1,48,64)
                                              │
                                              ▼
                                             ε̂
```

### 1.5 形状速查

| 步骤 | 形状 |
|---|---|
| 输入 `z_t` | `(B,1,48,64)` |
| `feat1` | `(B,128,48,64)` |
| `feat2` | `(B,256,24,32)` |
| `feat3` | `(B,256,12,16)` |
| image tokens | `(B,192,256)` |
| sensor tokens | `(B,8,256)` |
| concat tokens | `(B,200,256)` |
| Transformer 输出 | `(B,200,256)` |
| 去掉 sensor 后 | `(B,192,256)` |
| reshape | `(B,256,12,16)` |
| 上采样一次 | `(B,256,24,32)` |
| `conv4` 后 | `(B,128,24,32)` |
| 上采样两次 | `(B,128,48,64)` |
| 输出噪声 `ε̂` | `(B,1,48,64)` |

---

## 2. 三个关键点

### 2.1 为什么 ViTDecoder 里还有 CNN 降采样？

因为这里有两级降采样：

```text
AE Encoder：   192×256 → 48×64
ViTDecoder：   48×64   → 12×16
```

ViTDecoder 内部再降采样，是为了：

1. **减少 Transformer token 数**  
   `48×64 = 3072` 个 token；降到 `12×16 = 192` 个，注意力计算量约少 `16² = 256` 倍。
2. **让 CNN 提取局部特征**  
   CNN 擅长火焰边缘、局部纹理；Transformer 擅长全局关系。
3. **形成 U-Net 式多尺度结构**  
   CNN 降采样 → Transformer 瓶颈 → CNN 上采样 + 跳连接。

### 2.2 为什么传感器要拼成 token？

8 个测点不是全局标量，而是 8 个独立条件。每个测点变成 1 个 token 后：

```text
192 个图像 token + 8 个传感器 token = 200 个 token
```

Transformer 自注意力可以让每个空间位置自己决定关注哪些测点。

### 2.3 跳连接到底接了什么？

接的是 **同一次 CNN 编码器产生的多尺度特征**：

```text
feat1：浅层，高分辨率，保留细节
feat2：中层，中等尺度结构
feat3：深层，低分辨率语义
```

Transformer 在 `12×16` 上工作会丢细节，所以上采样时把 `feat3 / feat2 / feat1` 加回来。

---

## 3. 与传统 ViT、DiT 对比

### 3.1 三者左到右简图

**传统 ViT：**

```text
image ─► [patch embedding] ─► +pos ─► [Transformer Encoder ×L] ─► [CLS/MLP head] ─► class
```

**DiT：**

```text
latent/image ─► [patchify] ─► +pos ─► [DiT Block ×L: adaLN(t,class) + MHSA + MLP] ─► [unpatchify] ─► noise/velocity
```

**FlameDiff ViTDecoder：**

```text
z_t ─► [CNN Enc] ─► [flatten] ─► tokens + s + t ─► [Transformer×8] ─► [CNN Dec + skips] ─► ε̂
```

### 3.2 对比表

| 维度 | 传统 ViT | DiT | FlameDiff ViTDecoder |
|---|---|---|---|
| 输入 | 原始图像 patch | latent / image patch | latent `z_t` `(48,64)` |
| 前端 | patch embedding | patchify + linear | CNN 多尺度降采样 |
| token 数 | 例如 196 | 依 patch 大小而定 | 192 图像 + 8 传感器 |
| 条件注入 | class token 或无 | adaLN 注入 `t` / class | 传感器 token 拼接 + 时间加性嵌入 |
| Transformer | Encoder | DiT blocks | 8 层 TransformerEncoder |
| 后端 | MLP 分类头 | unpatchify | CNN 上采样 + 3 个跳连接 |
| 输出 | 类别 | 噪声 / 速度 patch | 噪声图 `(B,1,48,64)` |
| 多尺度 | 无 | 无，纯 Transformer | 有，U-Net 式跳连接 |
| 结构类型 | 纯 Transformer | 纯 Transformer 扩散主干 | CNN-Transformer 混合 |
| 主要用途 | 图像识别 | 扩散生成 | 隐空间扩散去噪 |

### 3.3 一句话区分

- **ViT**：图像 → patch token → Transformer → 分类。
- **DiT**：latent/image → patch token → Transformer 扩散块 → 预测噪声/速度。
- **ViTDecoder**：latent → CNN 多尺度编码 → Transformer 全局建模 → CNN 解码 + 跳连接 → 预测噪声。

所以 ViTDecoder 可以理解为：

> **一个带 U-Net 跳连接的 CNN-Transformer 混合去噪器，角色像 DiT，但结构不是纯 DiT。**

---

## 4. 代码索引

原版 `bd86d2b`：

- ViTDecoder 定义：`model/ViTDecoder.py:13-104`
- ViTDecoder 前向：`model/ViTDecoder.py:107-153`
- CNN 降采样：`model/ViTDecoder.py:121-123`
- 传感器 token 拼接：`model/ViTDecoder.py:133-138`
- Transformer：`model/ViTDecoder.py:138`
- 跳连接 1：`model/ViTDecoder.py:142-143`
- 跳连接 2：`model/ViTDecoder.py:145-146`
- 跳连接 3：`model/ViTDecoder.py:148-149`
- 输出噪声：`model/ViTDecoder.py:151`
