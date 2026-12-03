# FlameDiff 完整架构与流程分析

> 本文基于仓库当前代码（含本地复现所做的配置与加载修改）整理，重点说明数据流、两阶段训练、网络结构、扩散过程、采样推理，以及模型背后的燃烧物理与生成式建模概念。
>
> 行号引用格式为 `文件:行号`，便于直接跳转查看。

---

## 1. 项目定位与核心思想

FlameDiff 的目标是：**根据少量稀疏传感器测点，生成完整的二维湍流火焰温度场**。

核心思想可以概括为两阶段：

1. **自编码器（AutoEncoder）**：把高分辨率温度场 `(1,192,256)` 压缩成低维隐变量 `(1,48,64)`，并保证可以重建回来。
2. **隐空间扩散模型（Latent Diffusion）**：在压缩后的隐空间上训练 DDPM，用 8 个传感器点的温度值作为条件，学习条件分布

$$
p(z_0 \mid s),\quad s=(T_1,\dots,T_8)
$$

推理时从高斯噪声出发，逐步去噪得到 $z_0$，再解码回完整温度场。

需要特别强调：**模型不是图像到图像的转换**。推理时虽然传入了一张参考帧，但代码只用它提取 8 个传感器值，整张参考帧的空间信息并不会作为条件输入（详见 9.2 节）。

---

## 2. 总体结构流程图

先看整体：数据从哪里来、两个阶段分别做什么、推理时如何生成。

```text
[数据来源] H2 射流火焰 CFD/实验快照
  T, OH, HO2；9 个工况 × 5 个切片 × 200 帧
  本仓库只使用 T，形状 (N, 192, 256)
        │
        ▼
[数据集] (9000, 192, 256)
        │
        ├──► [阶段一：自编码器 E/D] ──► z0 = E(T)  (B,1,48,64)
        │
        └──► [8 个传感器值 s = (T_1,...,T_8)]
                       │
                       ▼
[阶段二：隐空间条件扩散 Latent DDPM]
  z_t = √ᾱ_t z0 + √(1-ᾱ_t) ε
  ε̂ = ViT_θ(z_t, t, s)
  loss = ||ε - ε̂||²
                       │ 训练完成
                       ▼
[推理] z_T ~ N(0,I)
       z_T → z_{T-1} → ... → z_0   （1000 步反向去噪）
       T̂ = D(z_0)
                       │
                       ▼
[输出] 生成温度场 T̂ (192×256)
```

同一流程的 Mermaid 版本（若你的 Markdown 查看器支持 Mermaid）：

```mermaid
flowchart TD
    A["数据快照 T, OH, HO2"] --> B["数据集 (9000,192,256)"]
    B --> C["阶段一 自编码器 E/D"]
    C --> D["隐变量 z0 (B,1,48,64)"]
    B --> E["8 个传感器值 s (B,8)"]
    D --> F["加噪 z_t"]
    E --> G["ViT 噪声预测器"]
    F --> G
    H["时间步 t"] --> G
    G --> I["预测噪声"]
    I --> J["MSE 损失"]
    K["z_T ~ N(0,I)"] --> L["DDPM 反向采样 1000 步"]
    E --> L
    L --> M["z0"]
    M --> N["Decoder D"]
    N --> O["反归一化"]
    O --> P["生成温度场"]
```

---

## 3. 物理背景与生成概念

这一节不展开深度学习基础，而是解释“温度场是什么、为什么难、为什么可以用生成模型来做”。

### 3.1 温度场与数据集

温度场是一个定义在二维空间上的标量场：

$$
T = T(x,y)
$$

其中 $x,y$ 是空间坐标，$T$ 的单位是开尔文（K）。在本数据集中，温度大致在 300–1600 K 之间：低温区接近来流/环境温度，高温区对应燃烧反应放热形成的火焰面。

仓库使用的数据集名为 `H2_Tco_jet_flames_3fields`，从命名和目录结构看：

| 维度 | 含义 |
| --- | --- |
| `T1030 ... T1080` | 9 个工况，命名很可能对应不同的伴流/来流温度 `Tco` |
| `grade_192_256_npdata_0/36/72/108/144` | 5 个周向切片（角度） |
| `200` | 每个切片的时间快照数 |
| `192×256` | 单帧二维网格分辨率 |
| `T` / `OH` / `HO2` | 温度场与两种中间组分场 |

仓库只读取了 `T.npy`，也就是温度场；`OH.npy` 和 `HO2.npy` 没有参与训练。OH 和 HO2 是燃烧中的中间自由基，常被当作反应区/火焰面的指示量。也就是说，这份数据原本包含“温度 + 组分”的多物理场信息，而当前模型只学了温度这一路。

需要说明的是：仓库没有给出求解器、边界条件和工况参数的完整说明，上面的物理解释是按非预混 H2 射流火焰的通用背景来介绍的。

### 3.2 湍流燃烧的基本物理

这类火焰通常是**非预混射流火焰**：燃料（H2）从中心喷出，氧化剂在伴流中，二者通过湍流混合后才能反应。控制它的基本物理包括：

1. **质量守恒与动量守恒**：流场由 Navier–Stokes 方程描述，湍流产生各种尺度的涡结构。
2. **组分输运**：每种组分 $Y_k$ 满足带反应源项的对流–扩散方程。
3. **能量/温度输运**：温度由能量方程决定，反应放热是源项。

可以用简化形式表示：

$$
\frac{\partial \rho}{\partial t}+\nabla\cdot(\rho \mathbf u)=0
$$

$$
\frac{\partial (\rho \mathbf u)}{\partial t}+\nabla\cdot(\rho \mathbf u\mathbf u)
=-\nabla p+\nabla\cdot\boldsymbol\tau
$$

$$
\frac{\partial (\rho Y_k)}{\partial t}+\nabla\cdot(\rho \mathbf u Y_k)
=\nabla\cdot(\rho D_k\nabla Y_k)+\dot\omega_k
$$

$$
\rho c_p\left(\frac{\partial T}{\partial t}+\mathbf u\cdot\nabla T\right)
=\nabla\cdot(\lambda\nabla T)+Q
$$

其中 $\dot\omega_k$ 是化学反应源项，$Q$ 是放热项。实际 CFD 还要加上状态方程、反应机理、边界条件等。

湍流的关键特征：

- **多尺度**：大涡决定整体形态，小涡决定褶皱和细部结构。
- **非线性**：对流项 $\mathbf u\cdot\nabla T$ 使场不断被拉伸、折叠。
- **火焰–湍流相互作用**：湍流会皱褶火焰面，改变局部混合和反应速率。
- **高维、昂贵**：一次高保真 CFD 计算可能需要大量机时，难以实时或大规模采样。

这解释了为什么温度场看起来像一条被不断扭曲的高温羽流：它同时受射流、浮力、剪切层和化学反应控制。

### 3.3 从 CFD 到数据驱动生成

把很多时刻、很多工况的 CFD 快照收集起来，就得到一个数据分布：

$$
T \sim p(T)
$$

生成模型的目标不是重新求解 PDE，而是**学习这个分布的近似**，从而快速采样出“看起来像真实火焰”的场。这类模型常被称为**代理模型/数据驱动降阶模型**。

FlameDiff 的具体做法是：

1. 用自编码器把高维温度场压到低维隐空间，得到 $z_0=E(T)$。
2. 用扩散模型学习隐变量的分布 $p(z_0)$。
3. 条件生成时学习 $p(z_0\mid s)$，其中 $s$ 是 8 个传感器读数。
4. 采样得到 $z_0$ 后，用解码器 $D$ 还原温度场。

这和**非线性降阶模型（ROM）**的思路很像：自编码器类似非线性 POD，隐变量是低维模态系数；扩散模型则负责学习这些系数的概率分布。区别在于，这里的降阶和生成都是数据驱动的，不显式保留 PDE 结构。

### 3.4 条件生成与反问题

给定 8 个传感器点的温度：

$$
s=(T(x_1,y_1),\dots,T(x_8,y_8))
$$

模型要回答的是：

$$
\text{给定 } s\text{，完整的温度场可能是什么？}
$$

这是一个典型的**不适定反问题**：

- 8 个标量远少于 192×256 个未知量。
- 满足同样 8 个测点的温度场有很多种。
- 因此不存在唯一答案，只存在一个条件分布 $p(T\mid s)$。

所以模型输出的是**一个可能的实现**，而不是唯一真值。不同的随机噪声会得到不同的小尺度结构，但都应该与这 8 个测点一致。这一点和超分辨率、图像修补、数据同化有相似之处，但这里的条件不是空间掩码，而是稀疏点观测。

### 3.5 扩散生成过程的物理直觉

扩散模型的训练过程可以理解为：

1. 对真实隐变量 $z_0$ 逐步加噪，直到接近纯高斯噪声。
2. 训练网络在所有噪声等级上预测“被加入的噪声”。
3. 采样时从纯噪声开始，逐步去掉噪声，先形成大尺度结构，再补全小尺度细节。

因此生成过程具有**由粗到细**的特点：

- 高噪声阶段：决定火焰的整体位置、长度、大尺度弯曲。
- 中噪声阶段：形成火焰面的主要褶皱和高温区轮廓。
- 低噪声阶段：补全局部细节和纹理。

传感器条件 $s$ 在每一步都参与噪声预测，相当于不断把生成结果“拉回”到满足测点约束的区域。需要强调的是，这不是时间推进，也不是在模拟火焰随时间的演化；每次采样得到的是一个独立的、与测点相容的瞬时场。

### 3.6 物理一致性与评价

当前训练损失只有噪声预测的 MSE：

$$
L=\mathbb E\left\|\epsilon-\epsilon_\theta(z_t,t,s)\right\|^2
$$

它并不知道质量守恒、动量守恒、能量守恒，也不知道边界条件。因此生成场可能在视觉上合理，但不严格满足物理约束。

评价这类生成结果时，除了像素级误差，还应关注物理统计量：

- 平均温度场、RMS 脉动场
- 温度概率密度函数（PDF）
- 能谱/空间相关函数
- 火焰长度、高温区面积、OH 层位置
- 边界条件和测点约束的满足程度
- 不同随机种子下结果的统计稳定性

如果要做更严格的物理约束，可以考虑在损失中加入 PDE 残差、边界条件、组分耦合或多场联合生成。

### 3.7 传感器与可观测性

8 个传感器是固定的空间点，模型只能从这些点的读数推断全场。传感器位置、数量和覆盖范围会直接影响信息量：

- 测点落在高温区、剪切层还是低温区，提供的信息不同。
- 测点太集中时，远处结构主要靠数据先验“猜”。
- 换测点位置通常需要重新训练或修改条件编码方式。

当前实现把每个传感器值编码成一个 token，让 Transformer 自己学习测点与空间结构之间的关系。

### 3.8 与传统 CFD、PINN 的区别

理解 FlameDiff 的定位，可以把它和传统数值模拟、物理信息神经网络做个对比：

| 方法 | 是否显式求解 PDE | 输出 | 优点 | 局限 |
| --- | --- | --- | --- | --- |
| 传统 CFD | 是 | 给定边界/初值的一个确定解 | 物理可信、可解释 | 计算昂贵，难以大量采样 |
| PINN | 是（通过损失中的 PDE 残差） | 通常是一个解或参数化解 | 无需网格、可嵌入物理 | 训练困难，多解/多尺度问题挑战大 |
| FlameDiff | 否 | 条件分布 $p(T\mid s)$ 的样本 | 采样快、可生成多个实现 | 依赖数据，物理一致性无保证 |

因此 FlameDiff 更像一个**快速代理模型/生成式降阶模型**：

- 它不替代高保真 CFD，而是学习 CFD 数据的统计规律。
- 它适合做快速预览、不确定性量化、稀疏测点重建、集合生成。
- 如果要用于严格预测，需要额外加入物理约束或与数值求解器结合。

---

## 4. 代码结构与职责

| 文件 | 职责 |
| --- | --- |
| `dataset.py` | 扫描 `cache_path` 下所有 `T.npy`，拼接成 `(N,192,256)` 数据集 |
| `config/default_training.yaml` | Hydra 配置：数据路径、日志、传感器坐标、训练超参数 |
| `model/EnDeCoder.py` | 自编码器 `AutoEncoder` / `AutoDecoder` / `AutoEnDecoder` |
| `training/EnDecoderAgent.py` | 阶段一：自编码器的 PyTorch Lightning 训练模块 |
| `encoder_training.py` | 阶段一训练入口 |
| `model/ViTDecoder.py` | 阶段二：带 Transformer 瓶颈和跳连接的噪声预测网络 |
| `training/FlameAgent.py` | 阶段二：扩散训练、条件特征提取、采样生成 |
| `vit_training.py` | 阶段二训练入口 |
| `utils.py` | 把温度场画成对比图（非均匀网格 + `jet` 色图） |
| `inference.py` | 本地新增：自动加载最新 ckpt，生成并保存对比图 |
| `weights/EnDecoder_new.ckpt` | 预处理后的自编码器权重（裸 `state_dict`） |

---

## 5. 数据管线

### 5.1 数据组织

本地数据集结构（实际下载的 H2 火焰数据）：

```text
dataset/
└── H2_Tco_jet_flames_3fields/
    └── 9cases_slice_5_200_192_256/
        ├── T1030/
        │   ├── grade_192_256_npdata_0/T.npy
        │   ├── grade_192_256_npdata_36/T.npy
        │   ├── grade_192_256_npdata_72/T.npy
        │   ├── grade_192_256_npdata_108/T.npy
        │   └── grade_192_256_npdata_144/T.npy
        ├── T1035/ ...
        ├── ...
        └── T1080/ ...
```

- 9 个工况：`T1030, T1035, T1040, T1045, T1050, T1055, T1060, T1070, T1080`
- 每个工况 5 个切片（角度 0/36/72/108/144）
- 每个 `T.npy` 形状 `(200, 192, 256)`，`float32`
- 总计 `9 × 5 × 200 = 9000` 帧

`config/default_training.yaml:1` 中 `cache_path` 指向 `9cases_slice_5_200_192_256` 这一层，而不是整个 `dataset/`，原因是 `dataset.py` 会递归匹配所有名为 `T.npy` 的文件，而 `dataset/scripts/T.npy` 是 `(300,64,64)` 的另一份数据，混入后会导致拼接失败。

### 5.2 加载逻辑

`dataset.py:22-31`：

```python
for dirpath, dirnames, filenames in tqdm(os.walk(self._cache_path)):
    for file in filenames:
        if file == 'T.npy':
            data = np.load(os.path.join(dirpath, file))
            if self._data is None:
                self._data = data
            else:
                self._data = np.concatenate((self._data, data), axis=0)
```

- 只认文件名完全等于 `T.npy`
- 沿第 0 维（帧数）拼接
- 全部数据一次性读入内存，最终得到 `(9000,192,256)`
- `dataset.py:39-40` 的 `__getitem__` 返回 `(1,192,256)` 的单帧张量

### 5.3 归一化

两个阶段都在 Agent 内部做全局 min-max 归一化：

```python
batch = (batch - self.min_v) / (self.max_v - self.min_v)
```

- `min_v` / `max_v` 来自整个数据集（本地约 304 / 1638）
- 归一化后温度值在 `[0,1]`
- 生成结束后再反归一化：`img * (max_v - min_v) + min_v`

对应代码：

- 阶段一：`training/EnDecoderAgent.py:26-40`
- 阶段二训练：`training/FlameAgent.py:49-50`
- 阶段二采样：`training/FlameAgent.py:125-126`、`:141-142`

### 5.4 传感器坐标约定

配置中 `config/default_training.yaml:8`：

```yaml
sensors: [[20, 95], [70, 95], [110, 80], [110, 110], [160, 75], [160, 120], [200, 75], [200, 120]]
```

`training/FlameAgent.py:97-112` 的提取逻辑：

```python
idx = self.sensors[:, [1, 0]]      # 交换两列
idx_row = idx[:, 0]                # 行索引
idx_col = idx[:, 1]                # 列索引
feature = batch[:, :, idx_row, idx_col].squeeze(1).reshape(B, -1)
```

因此每个 `[a, b]` 的实际含义是：

- `a` → 列索引（宽度方向，`0 ≤ a < 256`）
- `b` → 行索引（高度方向，`0 ≤ b < 192`）

即配置里写的是 `(x, y)`，代码交换后按 `(row, col)` 取值，最终得到 `(B, 8)` 的传感器温度向量。

### 5.5 训练/验证划分

`encoder_training.py:19` 与 `vit_training.py:22` 都用 `random_split` 做 80/20 划分。阶段二在划分前调用了 `pl.seed_everything(cfg.seed)`（`vit_training.py:20`），阶段一没有设种子。

---

## 6. 阶段一：自编码器

### 6.1 训练入口

`encoder_training.py:16-29`：

```python
dataset = FlameDiffDataset(cache_path=cfg.cache_path)
train_data, val_data = random_split(dataset, [int(len(dataset) * 0.8), ...])
train_data_loader = DataLoader(train_data, **cfg.dataloader)
val_data_loader = DataLoader(val_data, **cfg.dataloader)

max_v, min_v = dataset.max_min()
agent = AutoEncoderAgent(max_v=max_v, min_v=min_v)
trainer = pl.Trainer(**cfg.trainer, devices=[1, 2, 3, 4, 5, 6, ], ...)
trainer.fit(agent, train_dataloaders=train_data_loader, val_dataloaders=val_data_loader)
```

注意：`devices` 是写死在脚本里的，不受 `config` 控制；本地只有 5 张卡（0–4），需要按实际修改。

### 6.2 编码器结构

`model/EnDeCoder.py:5-32` 的 `AutoEncoder`：

| 层 | 操作 | 输出形状 |
| --- | --- | --- |
| 输入 | 归一化温度场 | `(B,1,192,256)` |
| `conv1` | Conv2d 3×3, 1→64 + SELU | `(B,64,192,256)` |
| `conv2` | Conv2d 5×5, 64→64 + SELU | `(B,64,192,256)` |
| `pool1` | MaxPool2d 2×2 | `(B,64,96,128)` |
| `conv3` | Conv2d 3×3, 64→128 + SELU | `(B,128,96,128)` |
| `conv4` | Conv2d 5×5, 128→128 + SELU | `(B,128,96,128)` |
| `pool2` | MaxPool2d 2×2 | `(B,128,48,64)` |
| `proj1` | Linear 128→64 + SELU | `(B,48,64,64)` |
| `proj2` | Linear 64→1 + `tanh` | `(B,48,64,1)` |
| 输出 | permute | `(B,1,48,64)` |

要点：

- 空间分辨率缩小 4 倍：`192×256 → 48×64`
- 通道从 1 升到 128 再压回 1
- 末尾 `tanh` 把隐变量限制在 `[-1,1]`
- 类注释里写的是 `(1,24,32)`（`model/EnDeCoder.py:64`），但**实际输出是 `(1,48,64)`**，`ViTDecoder` 也是按 `48×64` 设计的，以代码为准

### 6.3 解码器结构

`model/EnDeCoder.py:34-59` 的 `AutoDecoder`：

| 层 | 操作 | 输出形状 |
| --- | --- | --- |
| 输入 | 隐变量 | `(B,1,48,64)` |
| `proj1` | Linear 1→64 + SELU | `(B,48,64,64)` |
| `proj2` | Linear 64→128 + SELU | `(B,48,64,128)` |
| `conv5` | Conv2d 5×5, 128→128 + SELU | `(B,128,48,64)` |
| 上采样 | `F.interpolate(scale_factor=2)` | `(B,128,96,128)` |
| `conv6` | Conv2d 3×3, 128→64 + SELU | `(B,64,96,128)` |
| 上采样 | `F.interpolate(scale_factor=2)` | `(B,64,192,256)` |
| `conv7` | Conv2d 5×5, 64→64 + ReLU | `(B,64,192,256)` |
| `conv8` | Conv2d 3×3, 64→1 + ReLU | `(B,1,192,256)` |

解码器没有跳连接，是普通的对称自编码器；最后用 ReLU 保证输出非负，符合温度场的物理含义。

### 6.4 损失、优化器与 checkpoint

`training/EnDecoderAgent.py`：

- 前向：`pred = self._model(batch)`，重构目标就是归一化后的输入（`:26-30`）
- 损失：`F.mse_loss(pred, batch)`（`:30`、`:38`）
- 优化器：Adam，`lr=1e-4`（`:42-43`）
- checkpoint：每 20 个 epoch 保存，`save_top_k=-1` 全保留（`:45-52`）
- `load_from_checkpoint` 被重写成读取裸 `state_dict`（`:22-24`），但它与 Lightning 自带方法同名且签名不同，实际没有被调用

### 6.5 阶段一的作用

阶段一结束后得到：

- 编码器 $E: (B,1,192,256) \rightarrow (B,1,48,64)$
- 解码器 $D: (B,1,48,64) \rightarrow (B,1,192,256)$

阶段二会**冻结**整个 `AutoEnDecoder`：

```python
self.autoendecoder.eval()
self.autoendecoder.requires_grad_(False)
```

见 `training/FlameAgent.py:24-25`。因此阶段二的扩散只在隐空间上学习，不更新自编码器。

---

## 7. 阶段二：隐空间扩散

### 7.1 训练入口

`vit_training.py:17-35`：

```python
cfg.exp_name = 'vit'
pl.seed_everything(cfg.seed)
dataset = FlameDiffDataset(cache_path=cfg.cache_path)
train_dataset, val_dataset = random_split(dataset, [int(len(dataset)*0.8), ...])
...
max_v, min_v = dataset.max_min()
agent = FlameAgent(**cfg.flame_agent.params)
agent.max_v = max_v
agent.min_v = min_v
devices = [0, 1, 2, 3, 4, 5, 6]
trainer = pl.Trainer(**cfg.trainer, devices=devices, ...)
trainer.fit(agent, ...)
```

注意：

- `cfg.exp_name = 'vit'` 会覆盖命令行传入的 `exp_name`，所以 `vit_training.py` 的 exp 名固定为 `vit`
- `devices` 同样写死，需要按机器修改
- `cfg.flame_agent.params` 只包含 `endecoder_ckpt` 和 `sensors`；`ckpt_path` 在配置里被注释掉了（`config/default_training.yaml:14`）

### 7.2 单步训练流程

`training/FlameAgent.py:44-66` 的 `_step`：

```python
batch = (batch - min_v) / (max_v - min_v)          # [0,1]
feature = self._sample_feature(batch)              # (B,8) 传感器值
img = self.autoendecoder.encoder(batch)            # (B,1,48,64) 隐变量 z0
noise = torch.randn_like(img)                      # ε ~ N(0,I)
timesteps = torch.randint(0, 1000, (B,1))          # t ~ U{0,...,999}
noisy_img = self.scheduler.add_noise(img, noise, timesteps)
pred_noise = self.vitdecoder(noisy_img, feature, timesteps.float())
loss = F.mse_loss(pred_noise, noise)
```

对应张量流：

```text
T (B,1,192,256)
  ├─► 归一化 ─► _sample_feature ─► s (B,8)
  └─► Encoder E ─► z0 (B,1,48,64)
                        │
                        ├─► 随机 ε, t
                        ▼
                   z_t = √ᾱ_t z0 + √(1-ᾱ_t) ε
                        │
                        ▼
             ViT ε_θ(z_t, t, s) ─► ε̂ (B,1,48,64)
                        │
                        ▼
                 MSE(ε̂, ε)
```

### 7.3 DDPM 前向与反向

本仓库使用 `diffusers.DDPMScheduler` 默认配置（`training/FlameAgent.py:27`）。实测默认值：

| 参数 | 值 |
| --- | --- |
| `num_train_timesteps` | 1000 |
| `beta_start` / `beta_end` | 1e-4 / 0.02 |
| `beta_schedule` | linear |
| `variance_type` | fixed_small |
| `prediction_type` | epsilon |
| `clip_sample` | True（范围 `[-1,1]`） |
| `timestep_spacing` | leading |

前向加噪：

$$
q(z_t\mid z_0)=\mathcal N\left(\sqrt{\bar\alpha_t}z_0,\ (1-\bar\alpha_t)I\right)
$$

即

$$
z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\epsilon
$$

训练目标：

$$
L=\mathbb E_{z_0,t,\epsilon}\left\|\epsilon-\epsilon_\theta(z_t,t,s)\right\|^2
$$

反向采样：

$$
z_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(z_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(z_t,t,s)\right)+\sigma_t\xi
$$

`clip_sample=True` 会把预测的 $z_0$ 裁剪到 `[-1,1]`，与编码器 `tanh` 的隐变量范围一致。

### 7.4 优化器与训练设置

`training/FlameAgent.py:68-69`：

```python
return torch.optim.Adam(self.vitdecoder.parameters(), lr=1e-5)
```

- 只优化 `vitdecoder`，自编码器冻结
- 学习率 `1e-5`（比阶段一的 `1e-4` 小一个数量级）
- `config/default_training.yaml:16-21`：`strategy: ddp`、`gradient_clip_val: 1.0`、`check_val_every_n_epoch: 50`、`max_epochs: 2000`（README 中阶段二示例为 10000）

### 7.5 checkpoint 与可视化回调

`training/FlameAgent.py:71-95`：

- `ModelCheckpoint`：文件名 `flame-{epoch:02d}-{val_loss:.2f}`，`monitor='val_loss'`，`save_top_k=-1`，`every_n_epochs=50`
- `GenerateCallback`：每个验证 epoch 结束时，从验证集取一个 batch，调用 `generate`，用 `utils.visualize` 画图并写入 TensorBoard 的 `val_img_{epoch}`

因此训练结束后会在：

```text
exp/<exp_name>/<timestamp>/vit/version_0/checkpoints/
```

下得到每 50 个 epoch 一个的 `flame-*.ckpt`，以及同目录的 `events.out.tfevents.*`。

### 7.6 条件信息如何进入网络

条件只有两类：

1. **传感器特征** $s \in \mathbb R^8$：由参考帧在 8 个固定坐标处采样得到，归一化后作为标量
2. **时间步** $t$：当前噪声等级

两者在 `ViTDecoder` 中分别编码，详见下一节。

---

## 8. ViTDecoder 结构详解

`model/ViTDecoder.py:13-104` 定义网络，`:107-153` 是前向。

### 8.1 输入输出

```python
def forward(self, x, f, t):
    # x: (B,1,48,64) 带噪隐变量
    # f: (B,8)      传感器值
    # t: (B,1)      时间步
    # return: (B,1,48,64) 预测噪声
```

### 8.2 卷积编码器

| 模块 | 操作 | 输出形状 |
| --- | --- | --- |
| `conv1` | 3×3 1→64 + SiLU；5×5 64→64 + SiLU；5×5 64→128 + SiLU | `feat1 (B,128,48,64)` |
| `conv2` | 3×3 stride2 128→128；5×5 128→128；5×5 128→256 | `feat2 (B,256,24,32)` |
| `conv3` | 3×3 stride2 256→256；5×5；5×5 | `feat3 (B,256,12,16)` |

`feat1` / `feat2` / `feat3` 同时也是后面解码阶段的跳连接来源。

### 8.3 Transformer 瓶颈与条件注入

`model/ViTDecoder.py:125-140`：

```python
feat3_flat = feat3.flatten(2).transpose(1, 2)       # (B,192,256)
t_embed = timestep_embedding(t, d_model)            # (B,256)
t_embed = self.time_embed(t_embed).unsqueeze(1)     # (B,1,256)
features = self.feat_mlp(f.unsqueeze(-1).float())   # (B,8,256)
tokens = torch.cat([feat3_flat, features], dim=1)   # (B,200,256)
tokens = tokens + self.pos_embed + t_embed
tokens = self.transformer_encoder(tokens)
```

细节：

- `12×16 = 192` 个图像 token，`+8` 个传感器 token = `200` 个 token
- `pos_embed` 是可学习参数，形状 `(1,200,256)`（`model/ViTDecoder.py:84`）
- 时间步先做正弦编码，再经过两层 MLP，广播加到所有 token 上
- 每个传感器标量独立经过 `feat_mlp: Linear(1→256) → SiLU → Linear(256→256)`，得到 8 个 token
- 传感器 token 与图像 token **直接拼接**后一起做自注意力，没有单独的交叉注意力模块
- Transformer：8 层、8 头、`dim_feedforward=1024`、GELU、dropout 0.1（`model/ViTDecoder.py:75-79`）

### 8.4 解码器与跳连接

`model/ViTDecoder.py:140-151`：

```python
tokens = tokens[:, :H * W, :]                       # 丢掉 8 个传感器 token
feat3_enhanced = tokens.transpose(1, 2).reshape(B, C, H, W)
feat3_enhanced += feat3                             # 跳连接 1
feat3_enhanced = F.interpolate(feat3_enhanced, scale_factor=2)
feat3_enhanced += feat2                             # 跳连接 2
up1 = self.conv4(feat3_enhanced)                    # 256→128
up2 = F.interpolate(up1, scale_factor=2)
up2 += feat1                                        # 跳连接 3
noise_map = self.conv5(up2)                         # → 1 通道
```

形状变化：

```text
(B,256,12,16)
  → 上采样 → (B,256,24,32) → +feat2
  → conv4 → (B,128,24,32)
  → 上采样 → (B,128,48,64) → +feat1
  → conv5 → (B,1,48,64)
```

跳连接的作用是弥补 Transformer 下采样过程中丢失的高频、小尺度火焰结构。

### 8.5 前向形状汇总

| 阶段 | 张量 | 形状 |
| --- | --- | --- |
| 输入隐变量 | `x` | `(B,1,48,64)` |
| 传感器 | `f` | `(B,8)` |
| 时间步 | `t` | `(B,1)` |
| 编码器浅层 | `feat1` | `(B,128,48,64)` |
| 编码器中层 | `feat2` | `(B,256,24,32)` |
| 编码器深层 | `feat3` | `(B,256,12,16)` |
| 图像 token | `feat3_flat` | `(B,192,256)` |
| 传感器 token | `features` | `(B,8,256)` |
| 拼接 token | `tokens` | `(B,200,256)` |
| Transformer 输出 | `tokens` | `(B,200,256)` |
| 取图像部分 | `tokens[:, :192]` | `(B,192,256)` |
| 还原特征图 | `feat3_enhanced` | `(B,256,12,16)` |
| 输出噪声 | `noise_map` | `(B,1,48,64)` |

---

## 9. 采样与推理

### 9.1 `generate` 的完整流程

`training/FlameAgent.py:114-143`：

```python
self.eval()
if torch.cuda.is_available():
    batch = batch.cuda()
    self.cuda()
if max_v/min_v:
    batch = (batch - min_v) / (max_v - min_v)
feature = self._sample_feature(batch)          # (B,8)
img = self.autoendecoder.encoder(batch)        # 计算后并未使用
noisy_img = torch.randn_like(img)              # 从纯噪声开始
timesteps = self.scheduler.timesteps.squeeze() # 999 → 0
for i in timesteps:
    timestep = torch.ones((B,1)) * i
    pred_noise = self.vitdecoder(noisy_img, feature, timestep)
    noisy_img = self.scheduler.step(pred_noise, i.int(), noisy_img)['prev_sample']
img = self.autoendecoder.decoder(noisy_img)
img = img * (max_v - min_v) + min_v
return img
```

步骤：

1. 取参考帧的 8 个传感器值（归一化后）
2. 从 $z_T \sim \mathcal N(0,I)$ 开始
3. 按 $t = 999, 998, \dots, 0$ 迭代，每步用 `ViTDecoder` 预测噪声，再由 `DDPMScheduler.step` 得到 $z_{t-1}$
4. 循环结束后得到 $z_0$
5. 用冻结的 `Decoder` 解码成 `(B,1,192,256)`
6. 反归一化回物理温度

### 9.2 一个关键澄清：参考帧不是条件图像

`generate` 第 128 行确实调用了 `self.autoendecoder.encoder(batch)`，但第 129 行立刻用 `torch.randn_like(img)` 覆盖了它。因此编码后的参考帧**没有参与生成**，只用来获得形状和 device。

真正进入模型的只有：

- 8 个传感器温度值
- 随机噪声
- 时间步

所以这是**稀疏测点条件下的随机生成**，不是“给定整张图去重建/超分”。同一组传感器值、不同随机种子会得到不同的火焰场实现。可视化中的 “Initial Frame” 是参考真值帧，用于对比，而不是模型输入。

### 9.3 `inference.py` 的流程

本地新增的 `inference.py` 用于离线生成对比图：

1. 用 Hydra 读取 `config/default_training.yaml`（`inference.py:39-40`）
2. 在 `exp/<exp_name>/` 下递归找 `checkpoints/flame-*.ckpt`，按 epoch 取最大（`inference.py:19-28`）
3. 加载数据集并取全局 min/max（`inference.py:48-49`）
4. 用固定种子随机选 `--num` 个样本（`inference.py:51-53`）
5. 构造 `FlameAgent`，设置 `max_v/min_v`，调用 `generate`（`inference.py:56-64`）
6. 对每个样本用 `utils.visualize` 画左右对比图并保存为 PNG（`inference.py:68-73`）

运行示例：

```bash
conda activate FlameDiff
CUDA_VISIBLE_DEVICES=1 python inference.py --num 4
```

输出默认在 `inference_output/compare_XX.png`。

---

## 10. 端到端张量流

### 10.1 训练阶段

```text
真实温度场 T
  (B,1,192,256)
        │
        ├── 归一化 ──► [0,1]
        │                 │
        │                 ├── 8 点采样 ──► s (B,8)
        │                 │
        │                 └── Encoder E ──► z0 (B,1,48,64)
        │                                      │
        │                                      ├── 随机 t, ε
        │                                      ▼
        │                             z_t = √ᾱ_t z0 + √(1-ᾱ_t) ε
        │                                      │
        │                                      ▼
        │                        ViT ε_θ(z_t, t, s) ──► ε̂
        │                                      │
        │                                      ▼
        │                             loss = MSE(ε̂, ε)
        │
        └── Decoder D 只在阶段一训练时参与
```

### 10.2 推理阶段

```text
参考帧 T_ref
  (B,1,192,256)
        │
        ├── 归一化 ──► [0,1] ──► 8 点采样 ──► s (B,8)
        │
        └──（仅用于取形状，编码结果被丢弃）

z_T ~ N(0,I)  (B,1,48,64)
        │
        ▼
for t = 999 ... 0:
    ε̂ = ViT(z_t, t, s)
    z_{t-1} = DDPM_step(z_t, ε̂, t)
        │
        ▼
      z0 (B,1,48,64)
        │
        ▼
Decoder D ──► T̂ (B,1,192,256)
        │
        ▼
反归一化 ──► 物理温度场
```

---

## 11. 设计动机

### 11.1 为什么用隐空间扩散

直接在 `192×256` 上做注意力需要 `49152` 个 token；压缩到 `48×64` 后只有 `3072` 个位置，Transformer 瓶颈进一步下采样到 `12×16=192` 个 token。这样显存和计算量都大幅降低，使得在单机多卡上训练成为可能。

### 11.2 为什么用 CNN + Transformer 混合

- CNN 擅长局部纹理、上/下采样和细节恢复
- Transformer 擅长长程依赖，适合建模火焰的整体形态、褶皱和湍流结构
- 跳连接把浅层高分辨率特征直接送到解码端，避免细节被 Transformer 瓶颈抹平

### 11.3 为什么条件用 token 拼接

把 8 个传感器值编码成 8 个 token 后与图像 token 拼接，自注意力可以让每个空间位置自适应地关注不同传感器，实现一种隐式的、数据驱动的条件融合，而不需要手工设计融合规则。

### 11.4 为什么两阶段分开训练

- 自编码器只负责“压缩/重建”，目标简单、收敛稳定
- 扩散模型在固定隐空间上学习条件生成，避免隐空间随训练漂移
- 冻结自编码器显著减少阶段二的显存占用和可训练参数

---

## 12. 已知问题、限制与注意事项

### 12.1 代码层面的细节

- `model/EnDeCoder.py:64` 的 `AutoEnDecoder` 注释写 `(1,24,32)`，实际是 `(1,48,64)`
- `training/FlameAgent.py:102` 的 `_sample_feature` 返回值注释写 `(B,1,3,4)`，实际是 `(B,8)`
- `training/FlameAgent.py:128` 的注释写 `24,32`，实际是 `48,64`
- `training/FlameAgent.py:129` 计算了 `encoder(batch)` 但立即丢弃，参考帧的空间信息并未使用
- `training/EnDecoderAgent.py:22-24` 重写了 `load_from_checkpoint`，与 Lightning 原生方法冲突且未被调用
- `encoder_training.py` 没有设置随机种子，阶段一的数据划分不可复现
- 两个训练脚本的 `devices` 都写死在代码里，不受 YAML 控制
- `vit_training.py:19` 强制 `exp_name='vit'`，命令行覆盖无效
- 训练入口的 `trainer.fit` 没有传 `ckpt_path`，所以 `FlameAgent` 里的 `ckpt_path` 只加载权重，不会恢复 epoch 和优化器状态

### 12.2 数据层面的细节

- `dataset.py` 会加载全部数据到内存，并在拼接时反复 `np.concatenate`，数据量大时内存和耗时都会上升
- `cache_path` 必须避开 `dataset/scripts/T.npy`，否则形状不一致会报错
- 传感器坐标是硬编码的 8 个位置，换测点需要改配置甚至重训

### 12.3 模型与采样层面

- 自编码器是确定性的，没有 KL 正则，隐空间分布不一定接近标准高斯，重建误差会成为生成精度的上限
- 只有 8 个标量测点作为条件，没有利用空间掩码或完整初始帧
- 1000 步 DDPM 采样较慢，验证回调里每个验证 epoch 还会对 32 个样本做完整采样，开销较大
- `clip_sample=True` 和编码器 `tanh` 的范围一致，但如果更换自编码器需要重新检查这一假设

### 12.4 物理层面

- 损失只有噪声 MSE，没有显式约束质量、动量、能量守恒或边界条件
- 生成场可能在视觉上合理，但不满足严格的物理一致性
- 只生成温度单场，没有联合生成 OH/HO2 等多物理量
- 每个样本是独立瞬时场，没有时间连续性约束

---

## 13. 复现命令与当前配置

### 13.1 环境

```bash
conda env create -f environment.yml
# 已存在环境时：
conda env update -n FlameDiff -f environment.yml --prune
conda activate FlameDiff
```

### 13.2 关键配置

`config/default_training.yaml`：

```yaml
cache_path: /villa/huangyt24-srt/FlameDiff/dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256
exp_name: vit
log_dir: /villa/huangyt24-srt/FlameDiff/exp/${exp_name}/${now:%Y-%m-%d-%H-%M-%S}
endecoder_ckpt: /villa/huangyt24-srt/FlameDiff/weights/EnDecoder_new.ckpt
sensors: [[20, 95], [70, 95], [110, 80], [110, 110], [160, 75], [160, 120], [200, 75], [200, 120]]
```

### 13.3 训练

```bash
# 阶段一：自编码器
python encoder_training.py exp_name=autoencoder trainer.max_epochs=100

# 阶段二：隐空间扩散
python vit_training.py exp_name=vit trainer.max_epochs=10000
```

运行前记得把 `encoder_training.py:25` 和 `vit_training.py:29` 的 `devices` 改成实际可用 GPU。

### 13.4 推理

```bash
CUDA_VISIBLE_DEVICES=1 python inference.py --num 4
```

输出在 `inference_output/compare_*.png`。

### 13.5 查看训练结果

```bash
tensorboard --logdir exp --port 6006
```

checkpoint 位于：

```text
exp/<exp_name>/<timestamp>/vit/version_0/checkpoints/flame-epoch=XXXX-val_loss=X.XX.ckpt
```

---

## 14. 关键超参数速查

| 项目 | 值 | 位置 |
| --- | --- | --- |
| 温度场尺寸 | `192×256` | `dataset.py` |
| 隐变量尺寸 | `48×64` | `model/EnDeCoder.py` |
| 传感器数量 | 8 | `config/default_training.yaml:8` |
| 自编码器损失 | MSE | `training/EnDecoderAgent.py:30` |
| 自编码器优化器 | Adam, lr=1e-4 | `training/EnDecoderAgent.py:43` |
| 扩散损失 | MSE（噪声） | `training/FlameAgent.py:59` |
| 扩散优化器 | Adam, lr=1e-5 | `training/FlameAgent.py:69` |
| 扩散步数 | 1000 | `DDPMScheduler` 默认 |
| β 范围 | 1e-4 → 0.02 | `DDPMScheduler` 默认 |
| Transformer 层数 | 8 | `model/ViTDecoder.py:14` |
| 注意力头数 | 8 | `model/ViTDecoder.py:14` |
| d_model | 256 | `model/ViTDecoder.py:14` |
| batch size | 32 | `config/default_training.yaml:24` |
| 验证频率 | 每 50 epoch | `config/default_training.yaml:18` |
| checkpoint 频率 | 每 50 epoch | `training/FlameAgent.py:78` |
| 梯度裁剪 | 1.0 | `config/default_training.yaml:21` |

---

## 15. 可扩展方向

1. **更快的采样器**：把 `DDPMScheduler` 换成 `DDIMScheduler`、`DPMSolverMultistepScheduler`，将 1000 步降到几十步。
2. **更强的条件注入**：把传感器 token 拼接改成交叉注意力、FiLM 或空间掩码，支持任意数量/位置的测点。
3. **更好的自编码器**：使用 VAE 或带感知损失的压缩器，改善隐空间正则性和重建细节。
4. **物理约束**：在损失中加入 PDE 残差、边界条件、守恒量或多场耦合约束，提高物理一致性。
5. **多物理场联合生成**：同时生成 T、OH、HO2，利用组分信息约束反应区。
6. **时序建模**：当前是单帧条件生成，可以扩展到视频扩散或自回归，生成时间序列火焰场。
