1. 归一化：两个阶段都有

batch = (batch - min_v) / (max_v - min_v)

---

2. Loss

阶段一的损失就是重构 MSE：

T → Encoder → z → Decoder → T̂
loss = MSE(T̂, T)

阶段二的损失是噪声预测 MSE:
loss = F.mse_loss(pred_noise, noise)

阶段一：MSE( T̂ , T )       → 学压缩/重建
阶段二：MSE( ε̂ , ε )       → 学去噪

---

3. 优化器：Adam

Adam 1e-4 → 阶段一 AE
Adam 1e-5 → 阶段二 ViT

---

3. 初始版 inference.py 怎么输出图片？
流程是：
checkpoint
  → FlameAgent
  → generate()
  → 生成温度场 tensor
  → matplotlib visualize()
  → 保存 PNG

3.1 找 checkpoint
pattern = os.path.join(exp_root, "**", "checkpoints", "flame-*.ckpt")
ckpts = glob.glob(pattern, recursive=True)
return max(ckpts, key=parse_epoch)
见 a0660e5:inference.py:23-28。
它在：
exp/<exp_name>/**/checkpoints/flame-*.ckpt
下找所有 flame-*.ckpt，从文件名解析 epoch=，取 epoch 最大的那个。

3.2 读配置和数据集
cfg = compose(config_name="default_training")
dataset = FlameDiffDataset(cache_path=cfg.cache_path)
max_v, min_v = dataset.max_min()
见 a0660e5:inference.py:39-49。
然后固定随机种子，随机抽 --num 个样本：
generator = torch.Generator().manual_seed(args.seed)
indices = torch.randperm(len(dataset), generator=generator)[: args.num]
batch = torch.stack([dataset[int(i)] for i in indices])
见 a0660e5:inference.py:51-54。
这些样本是真值帧，后面用于左右对比。

3.3 加载模型
agent = FlameAgent(
    endecoder_ckpt=cfg.endecoder_ckpt,
    sensors=cfg.sensors,
    ckpt_path=ckpt_path,
)
agent.max_v = max_v
agent.min_v = min_v
见 a0660e5:inference.py:56-62。
FlameAgent.__init__ 里做两件事：
self.autoendecoder.load_state_dict(torch.load(endecoder_ckpt))
...
self.load_state_dict(torch.load(ckpt_path)["state_dict"])
- endecoder_ckpt：加载 Stage-1 AE
- ckpt_path：加载 Stage-2 扩散模型 checkpoint
a0660e5 还加了 map_location="cpu"，避免 GPU checkpoint 在无 GPU 环境下加载失败。

3.4 生成温度场
generated = agent.generate(batch)
见 a0660e5:inference.py:64。
generate() 内部：
1. 归一化参考帧
2. 从参考帧取 8 个测点 s
3. 编码参考帧得到 img，但立即丢弃
4. z_T ~ N(0, I)
5. 1000 步 DDPM 反向去噪
6. Decoder(z0)
7. 反归一化回 K
所以生成的温度场与参考帧不是逐像素对应；参考帧只提供 8 个测点，生成结果是条件分布中的一个随机样本。

3.5 变成 PNG
original = batch[:, 0].detach().cpu().numpy()
generated = generated[:, 0].detach().cpu().numpy()

for i in range(args.num):
    fig = visualize(original[i], generated[i])
    out_path = os.path.join(args.outdir, f"compare_{i:02d}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
见 a0660e5:inference.py:65-72。
visualize() 在 utils.py 里：
- 创建左右两张子图
- 左边标题 Initial Frame，右边 Generated Frame
- 用 pcolormesh + jet 画温度场
- 固定色标范围 300–1600 K
- 使用非均匀物理网格，尽量接近真实火焰坐标
见 a0660e5:utils.py:48-66。
最终输出：
inference_output/compare_00.png
inference_output/compare_01.png
inference_output/compare_02.png
inference_output/compare_03.png