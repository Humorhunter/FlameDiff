# FlameDiff — Unconditional Latent Diffusion & Adap-DPS for Turbulent Flame Reconstruction

Canonical **unconditional** FlameDiff codebase built directly on the original FlameDiff structure (`config/default_training.yaml`, `dataset.py`, `encoder_training.py`, `vit_training.py`, `training/FlameAgent.py`, `inference.py`), upgraded to pure PyTorch + PyYAML with leak-free temporal splits, standardized $\mathcal{N}(0,1)$ latents, cosine EMA training, and native **Adaptive Normalized DPS (`Adap-DPS`)** across **`2× / 4× / 8× / 16×` super-resolution**, **8-sensor reconstruction**, and **central inpainting**.

> **[v2.0 · mslatent3 ep710](https://github.com/Humorhunter/FlameDiff/releases/tag/v2.0-mslatent3-prior-ep710)** · One temperature prior for four SR scales, five sensor settings and three mask geometries.
>
> **Legacy Checkpoints (Release `v1.0-uncond-T-best`)**: [Download on GitHub Releases](https://github.com/Humorhunter/FlameDiff/releases/tag/v1.0-uncond-T-best) (`flamediff_uncond_T_prior_vit_best_ep136.pt`, `autoencoder_best_ep80.pt`, `ep1250.pt`)
>
> **Latest benchmark** · [ep710 on test135](./reports/ep710_test135/report.md) · [Reproduction steps](./reports/ep710_test135/README.md) · [All Reports (`reports/`)](./reports/README.md)
>
> **Archived scripts**: branch `archive/experiments-20261126` | **Original 3299-ep baseline ckpt**: branch `model/epoch-3299`

---

## Core Code Map

| File | Role |
|---|---|
| `config/default_training.yaml` | Single source of truth for channels (`data.fields`), temporal splits, AE/Prior architecture, and `Adap-DPS` defaults |
| `dataset.py` | Leak-free temporal split (`[0,130)` / `[140,160)` / `[170,200)`), train-only normalization, matched-channel loading (`["T"]` / `["T","OH","HO2"]`) |
| `model/EnDeCoder.py` | Upgraded `AutoEnDecoder` (`linear` latent/output, zero dead-ReLU) + optional `MultiScaleAutoEnDecoder` (`arch: mscae`) |
| `model/ViTDecoder.py` / `model/LatentUNet.py` | Unconditional `ViTDecoder` (`num_feats=0`, default) + optional 4-level `LatentUNet` (`prior_arch: unet`) |
| `training/EnDecoderAgent.py` | Pure-PyTorch Stage-1 AE wrapper (MSE + gradient L1 + latent reg, self-contained checkpoints) |
| `training/FlameAgent.py` | Pure-PyTorch Stage-2 unconditional diffusion agent: $\mathcal{N}(0,1)$ latent scaling, cosine DDPM, EMA, and native `sample_adap_dps()` |
| `encoder_training.py` / `vit_training.py` | Canonical Stage-1 AE & Stage-2 unconditional prior training scripts (frozen-AE latent RAM caching, Volta/Ampere/MPS/CPU auto-AMP) |
| `inference.py` | Native `Adap-DPS` inference & evaluation (`sr 2x–16x`, `sensors`, `inpaint`, `uncond`) reporting `RMSE`, `MAE`, `NMAE (%)`, `1200K IoU`, `HF%` |
| `eval_multitask_panel.py` | Paired observations, checkpoint and panel hashes, strict resume, four-draw timing |
| `generate_ep710_report.py` | Validate and summarize a full test135 run with CSV exports |
| `eval_sr_panel.py` | Batched multi-scale (`2×–16×`) evaluation on expanded test panels (`test45` / `test135` / `full`) reporting `mean ± std` with `--resume` |
| `train_eval_sr_multiscale_unet.py` | Dedicated per-scale (`2× / 4× / 8× / 16×`) supervised U-Net SR baselines |
| `test_uncond_flamediff.py` / `test_spatial_mmps.py` | Core end-to-end verification. Run `python -m pytest -q` to include physics and reproducibility tests |

---

## Quick Start

### 1. Environment & Tests
```bash
pip install torch numpy pyyaml matplotlib "diffusers>=0.31.0,<0.35"
pytest test_uncond_flamediff.py test_spatial_mmps.py -q   # 30/30 pass
```

### 2. Stage 1 — Train AutoEncoder
```bash
# Default: single-field T, upgraded AutoEnDecoder (linear latent/output)
python encoder_training.py --config config/default_training.yaml

# Optional: switch to 3-field matched channels or MSCAE via CLI overrides
python encoder_training.py --config config/default_training.yaml \
  --set exp_name=flamediff_3ch --set data.fields=T,OH,HO2 --set autoencoder.latent_channels=3
```

### 3. Stage 2 — Train Unconditional Prior (Adap-DPS Native)
```bash
# Default: unconditional ViTDecoder (num_feats=0), N(0,1) standardized latents, cosine EMA
python vit_training.py --config config/default_training.yaml

# Optional: switch to LatentUNet prior
python vit_training.py --config config/default_training.yaml \
  --set diffusion.prior_arch=unet --set diffusion.max_steps=15000
```

### 4. Zero-Retraining `Adap-DPS` Inference (`2× ~ 16×` SR, Sensors, Inpaint)
```bash
CKPT=outputs/flamediff_uncond/prior_vit/best.pt

python inference.py --ckpt "$CKPT" --task sr --sr-scale 4  --draws 4
python inference.py --ckpt "$CKPT" --task sr --sr-scale 16 --draws 4
python inference.py --ckpt "$CKPT" --task sensors --draws 4
python inference.py --ckpt "$CKPT" --task inpaint --draws 4
python inference.py --ckpt "$CKPT" --task uncond --num 4
```

### 5. Supervised U-Net Multi-Scale SR Baselines (`2× ~ 16×`)
```bash
python train_eval_sr_multiscale_unet.py \
  --data-root ../H2_Tco_jet_flames_3fields \
  --out-dir outputs/sr_unet_2x_16x --scales 2,4,8,16 --epochs 30
```

---

## Temperature-Field Visual Comparisons (`best_ep136.pt` / `ep1250.pt`, `test9`)

**1. `2× ~ 16×` Super-Resolution (`T1050`: Bicubic vs. Supervised U-Net vs. `ep3299` vs. `best_ep136 + Adap-DPS`)**
![2x to 16x SR comparison](./reports/figures/fig1_T_sr_2x_16x_compare.png)

**2. 8-Sensor Sparse Reconstruction Across 4 Cases (`T1030 / T1050 / T1060 / T1070`)**
![8-sensor multi-case comparison](./reports/figures/fig2_T_8sensors_multicase_compare.png)

**3. Single Weight (`best_ep136.pt`) Zero-Retraining Across 6 Tasks (`T1050`)**
![Single weight all tasks overview](./reports/figures/fig3_T_best_ep136_all_tasks.png)
