# DC-BD: Training-Free Fully Few-Shot Class-Incremental Audio Classification via Distribution Calibration and Balanced Decoding

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C.svg)](https://pytorch.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Backbone: Frozen AST](https://img.shields.io/badge/Backbone-Frozen%20AST-1E3A5F.svg)](https://github.com/YuanGongND/ast)

Official PyTorch implementation of **DC-BD**, a **training-free** framework for Fully Few-Shot Class-Incremental Audio Classification (FFCAC) built on a single frozen AudioSet-pretrained AST encoder. It combines **Temporal Statistics Pooling (TSP)**, **Distribution Calibration (DC)** with Cholesky-free low-rank sampling, and **Balanced Decoding (BD)** via log-domain Sinkhorn optimal transport—without fine-tuning or network expansion.

<p align="center">
  <img src="assets/framework.png" width="96%" alt="DC-BD framework">
</p>

## Repository Structure

```text
DC-BD/
├── assets/framework.png             # Framework overview
├── configs/{ls100,nsynth100}.yaml   # Dataset protocol & hyperparameters
├── mar_utils/                       # Dataset loaders & MAR-aligned DataManager
├── models/                          # Frozen AST + TSP, DC k-NN, Sinkhorn OT
├── scripts/download_ast_weights.py  # Download AudioSet AST checkpoint
├── run.py                           # Single-episode evaluation & ablation CLI
├── eval_100seeds.py                 # 100-seed evaluation (MAR protocol)
└── requirements.txt
```

## 1. Installation

Tested on Linux with Python 3.12, PyTorch 2.11, CUDA 12.8, and a single RTX 3090 (24 GB).

```bash
conda create -n dcbd python=3.12 -y
conda activate dcbd
pip install torch
pip install -r requirements.txt
```

`timm` is pinned to `~=0.9.16` because `timm>=1.0` removed the DeiT definitions required by AST.

## 2. Pretrained Weights

```bash
python scripts/download_ast_weights.py
```

If Dropbox is unavailable, download `audioset_10_10_0.4593.pth` manually from [YuanGongND/ast](https://github.com/YuanGongND/ast) or the [Weiyun mirror](https://share.weiyun.com/xRGK6zmg) and place it in `weights/`.

## 3. Data Preparation

Both 50-class, 10-session, 5-shot FFCAC benchmarks follow **MAR** (Interspeech 2025) and are available on ModelScope:
- **LS-100** (Speech, 2 s @ 16 kHz): [ModelScope](https://www.modelscope.cn/datasets/pp199124903/LS-100/summary)
- **NSynth-100** (Music, 4 s @ 16 kHz): [ModelScope](https://www.modelscope.cn/datasets/pp199124903/NSynth-100/summary)

```text
data/
├── librispeech_fscil/
│   ├── 100spks_segments/
│   ├── librispeech_fscil_train.csv
│   ├── librispeech_fscil_val.csv      # unused
│   └── librispeech_fscil_test.csv
└── The_NSynth_Dataset/
    ├── nsynth-100-fs-meta/
    │   ├── nsynth-100-fs_train.csv
    │   ├── nsynth-100-fs_val.csv    # unused
    │   ├── nsynth-100-fs_test.csv
    │   └── nsynth-100-fs_vocab.json
    ├── nsynth-train/
    ├── nsynth-val/
    └── nsynth-test/
```

## 4. Evaluation

### Single episode (`seed=1`)
```bash
python run.py --config configs/ls100.yaml --seed 1
python run.py --config configs/nsynth100.yaml --seed 1
```

### Full 100-seed evaluation (paper results)
Features are extracted once and reused across seeds `1..100`; per-run and summary CSVs (`MEAN`/`STD`, `ddof=1`) are saved to `results/`.
```bash
python -u eval_100seeds.py --config configs/ls100.yaml --runs 100
python -u eval_100seeds.py --config configs/nsynth100.yaml --runs 100
```

### Ablation switches
| Module | Enabled (default) | Disabled |
| :--- | :--- | :--- |
| TSP | `--pool-mode mean_std` | `--pool-mode mean` (use `--cov-scale 1.75` with DC) |
| DC + *k*-NN | `--distance knn` | `--distance cosine` |
| BD (OT) | `--decode-mode balanced` | `--decode-mode argmax` |

Use `--data-path` / `--ckpt` to override default paths, and `--runs 5` for a quick smoke test.

## Main Results

Averaged over 100 episodes (`seeds 1..100`) with identical hyperparameters across both datasets (see `configs/*.yaml`). Competitor numbers are quoted from MAR (Interspeech 2025).

**LS-100**

| Method | S0 | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | AA (%) ↑ | PD (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AISP (TASLP 2025) | 94.48 | 71.58 | 56.28 | 47.81 | 46.29 | 45.27 | 47.62 | 47.90 | 47.13 | 48.60 | 55.30 | 45.88 |
| MAR (Interspeech 2025) | 94.50 | 76.85 | 62.10 | 55.51 | 52.98 | 48.56 | 48.33 | 46.37 | 46.93 | **57.36** | 58.95 | **37.14** |
| **DC-BD (Ours)** | **95.86** | **77.30** | **64.08** | **56.16** | **56.50** | **54.59** | **56.38** | **56.55** | **55.53** | 56.48 | **62.94** (±2.37) | 39.38 (±2.33) |

**NSynth-100**

| Method | S0 | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | S9 | AA (%) ↑ | PD (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AISP (TASLP 2025) | 77.20 | 72.85 | 66.58 | 63.74 | 62.27 | 56.42 | 53.90 | 54.84 | 53.22 | 52.31 | 61.33 | 24.89 |
| MAR (Interspeech 2025) | **80.78** | 83.02 | 74.23 | 70.85 | 70.25 | 62.77 | 59.90 | 66.79 | 59.86 | 58.07 | 68.65 | 22.71 |
| **DC-BD (Ours)** | 79.98 | **83.07** | **81.04** | **80.93** | **80.02** | **74.66** | **71.63** | **72.59** | **68.72** | **69.57** | **76.22** (±1.85) | **10.41** (±4.59) |

**Orthogonal Ablation (NSynth-100)**

| Case | Base | 2 | 3 | 4 | 5 | 6 | 7 | **Ours** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TSP / DC / BD | ✗/✗/✗ | ✓/✗/✗ | ✗/✓/✗ | ✗/✗/✓ | ✓/✓/✗ | ✓/✗/✓ | ✗/✓/✓ | ✓/✓/✓ |
| AA (%) ↑ | 44.95 | 58.31 | 62.22 | 38.88 | 74.96 | 53.01 | 63.63 | **76.22** |
| PD (%) ↓ | 19.96 | 18.30 | 14.05 | 23.96 | 12.10 | 28.32 | 10.81 | **10.41** |

> **Runtime & Memory (RTX 3090):** ~63–68 s per episode (~2 h for 100 seeds). At `S9` with `M=4800`, FP32 cloud memory is `7.37 GB` and retrieval latency is `1.45 s` (`--samples-per-support 2400` halves both to `3.69 GB` / `0.73 s` with `75.86%` AA on NSynth-100).

## Citation

Coming soon.

## License

This project is released under the [MIT License](LICENSE).
