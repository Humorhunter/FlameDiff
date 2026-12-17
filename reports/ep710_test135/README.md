# ep710 复测与核验

[实验报告](report.md) · [完整指标与运行指纹](results.json) · [评测代码 dc0263c](https://github.com/Humorhunter/FlameDiff/commit/dc0263c7b70699d1ce00a40833fb27e324528fe6)

## 从记录生成报告

以下命令在仓库根目录运行，仅依赖 Python 标准库。历史 JSON 与本次结果分开保留，生成报告无需访问训练服务器。

```bash
D=reports/ep710_test135
python generate_ep710_report.py --results "$D/results.json" \
  --frame-metrics "$D/frames.csv" \
  --previous-results "$D/previous.json" \
  --historical-fno-sr "$D/fno_sr_history.json" \
  --historical-fno-sensors "$D/fno_sensors_history.json" \
  --out-dir "$D"
```

## 重跑推理

1. 准备 H2 三场原始数据目录。只使用温度 T。按训练帧 [0,130) 计算归一化范围，在九个已见工况、每个工况五张切片上各取 175、185、195 帧。样本顺序影响掩膜和随机种子，须核对 JSON 中的有序样本清单和温度数组 SHA-256。
2. 将 [v2.0](https://github.com/Humorhunter/FlameDiff/releases/tag/v2.0-mslatent3-prior-ep710) 的 best.pt 放入本地权重目录。复测只需要该文件与原始数据即可运行统一先验和传统插值方法。
3. 若要复测全部对照，另需 [v1.0](https://github.com/Humorhunter/FlameDiff/releases/tag/v1.0-uncond-T-best) 的四档 U-Net、中心遮挡 U-Net、4× FNO 与 1.5% 测点 FNO。后三个文件来自项目历史训练，未包含在这两个发布版中。可用 spatial.py 和 train_eval_sr_fno.py 重新训练，重新训练的权重需作为独立实验记录。核对各文件内容哈希，不能仅凭文件名判断。

```bash
DATA=/path/to/H2_Tco_jet_flames_3fields
W=/path/to/checkpoints
python eval_multitask_panel.py --data-root "$DATA" --panel test135 \
  --prior-ckpt "$W/best.pt" --unet-sr-dir "$W" \
  --unet-inpaint-ckpt "$W/unet-inpaint.pt" \
  --fno-sr-ckpt "$W/fno_sr_4x.pt" --fno-sensors-ckpt "$W/fno_sensors.pt" \
  --batch-size 15 --steps 100 --draws 4 --seed 0 --device cuda --bf16 \
  --dps-weight 0.30 --guidance-max-timestep 950 --save-fields \
  --out-dir outputs/ep710_test135 --resume
```

本次使用同一加载函数预先导出 test135.npz，运行时用 `--npz test135.npz` 代替 `--data-root`。数组键依次为 gt_k、cases、slices、frames、train_range。JSON 只记录样本元数据、数据指纹和聚合指标，不含温度场原始数据。远端使用源码快照，未复制 .git，源码哈希按执行平台上的文件顺序计算。更换代码、模型、数据、执行环境或推理参数时使用新目录。续跑只复用已完整保存的方法结果。

运行 `python audit_ep710_fields.py --run-dir outputs/ep710_test135 --out /tmp/frames.csv` 可从本次推理保存的温度场重算逐帧误差、锋面误差和样本离散度。仓库保留 [逐帧指标](frames.csv)。首批对照使用的源码包 SHA-256 为 `3be680f64bc8b4d052c9f4f29e52235f598fde2afc09d9f5895a5bbd723015b6`，包含 spatial_eval.py。评测后源码指纹清单增加该依赖，旧目录应使用原提交续跑。

## 评测约定

- 四档超分采用块平均观测，输出投影回测量值。每档 U-Net 单独训练，4× FNO 用于四档倍率，在 4× 上是同倍率对照。
- 测点 FNO 在 737 个随机测点条件下训练。固定 8 点同时改变密度和布局。30% 噪声以训练场温度标准差为基准。方法间共享每帧同一观测噪声，所有结果均投影到含噪观测。
- 遮挡 U-Net 只在中心遮挡训练。整场误差会被已知像素稀释，跨形态比较优先看缺失区。条带使用最近邻对照。
- 初始潜变量和 DDPM 各步随机噪声由同一个显式生成器控制。采样种子为 seed + 1000 × draw_index + batch_start。固定批大小重跑，不承诺跨硬件逐位一致。
- 每帧耗时为批处理摊销，扩散计入全部四次采样，不含磁盘读写与指标计算。传统算法与神经网络使用不同的批处理和预处理方式，不能直接把这些数字当作实时单帧延迟。
- 历史首段训练的最佳快照为 ep497。历史 JSON 缺少加载权重指纹，且中间扩散步的随机数未绑定到同一生成器。旧结果只用于描述性比较，不能将差异全部归因于继续训练。
