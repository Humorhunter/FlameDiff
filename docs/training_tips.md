1. 先装 pytest
当前 FlameDiff 环境没有 pytest：
conda activate FlameDiff
pip install pytest
2. 跑单元/端到端测试
cd /villa/huangyt24-srt/FlameDiff

# 全量
pytest test_uncond_flamediff.py test_spatial_mmps.py -q

# 只测 mslatent3
pytest test_uncond_flamediff.py -q -k mslatent3
如果不想装 pytest，spatial_mmps 可以直接用 unittest：
python -m unittest test_spatial_mmps -v
我刚跑过：26 个 unittest 全部通过，编译检查也通过。test_uncond_flamediff.py 需要 pytest，暂未跑。
3. 快速 smoke test
python -m py_compile \
  model/EnDeCoder.py training/FlameAgent.py training/EnDecoderAgent.py \
  vit_training.py encoder_training.py spatial.py \
  test_uncond_flamediff.py eval_sr_panel.py
我另外跑了一个 mslatent3 smoke：三级 latent shape、任意尺寸 roundtrip、collapse guard、无条件采样、Adap-DPS 都通过。
4. 训练流程
阶段一：
python encoder_training.py --config config/mslatent3_training.yaml
阶段二：
python vit_training.py --config config/mslatent3_training.yaml
快速跑通可临时覆盖参数：
python vit_training.py \
  --config config/mslatent3_training.yaml \
  --set exp_name=debug_mslatent3 \
  --set diffusion.max_steps=20 \
  --set diffusion.batch_size=4
5. 推理评测
CKPT=outputs/flamediff_mslatent3/prior_vit/best.pt

python inference.py --config config/mslatent3_training.yaml --ckpt "$CKPT" \
  --task sr --sr-scale 4 --draws 4

python inference.py --config config/mslatent3_training.yaml --ckpt "$CKPT" \
  --task sensors --draws 4
新的大样本 SR 评测：
python -u eval_sr_panel.py \
  --data-root ../H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256 \
  --panel test9 \
  --scales 2,4,8,16 \
  --prior-ckpt "$CKPT" \
  --out-dir outputs/eval_mslatent3_test9 \
  --batch-size 1 --steps 20 --draws 1 --max-samples 9
建议顺序：pytest -k mslatent3 → 阶段一 AE → 检查 AE 重建和 latent std → 阶段二 → inference.py / eval_sr_panel.py。

---

测完整的 AE：
python eval_autoencoder.py \
  --ckpt weights/EnDecoder_new.ckpt \
  --data-root dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256 \
  --split test \
  --panel all

---

train AE800:

  python encoder_training.py   --config config/default_training.yaml   --set exp_name=flamediff_AE800_tanhrelu   --set autoencoder.epochs=800   --set autoencoder.latent_activation=tanh   --set autoencoder.output_activation=relu --set cache_path=dataset/H2_Tco_jet_flames_3fields/9cases_slice_5_200_192_256