<div align="center">
  <p>
    <a href="https://www.cowmata.com/">
      <img src="assets/company-logo.svg" height="48" alt="YuanShangYuan"><img src="assets/cowmata-pro.svg" height="48" alt="COWMATA Pro">
    </a>
  </p>

  <h1>cowrepro</h1>

  <p><b>Tail-mounted IMU behaviour recognition, collar-to-tail transfer and same-day calibration</b></p>

  <p>
    <a href="https://www.cowmata.com/"><b>COWMATA Pro</b></a>
    &nbsp;·&nbsp;
    <a href="https://github.com/jiaosir-cow/cowtail"><b>CowTail</b></a>
  </p>

  <p>
    <a href="https://www.cowmata.com/"><img src="https://img.shields.io/badge/COWMATA%20Pro-cowmata.com-92C142" alt="COWMATA Pro"></a>
    <a href="https://github.com/jiaosir-cow/cowtail"><img src="https://img.shields.io/badge/Dataset-CowTail-1f4e79" alt="CowTail Dataset"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C" alt="PyTorch">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="License"></a>
  </p>
</div>

**cowrepro** provides the training, transfer, and evaluation algorithms for tail-root accelerometer recordings (`50 Hz`, `5.12 s` triaxial windows): a 32-feature chronological calibration and downsampling pipeline, an 828-parameter DCT-II constrained `HierarchicalCCNN` for collar-to-tail transfer, and leave-one-cow-out posture-transition classifiers.

<p align="center">
  <img src="assets/fig_workflow.png" width="100%" alt="Field acquisition, COWMATA Pro multi-camera review, and held-out four-state classification">
</p>

## Method

Mounting shifts and static gravity offsets between neck collars and tail rings corrupt raw DC levels while preserving oscillatory kinematics. `ZeroSumConv1d` initialises kernel-8 filters with orthonormal DCT-II rows ($k = 1, \dots, 4$) and projects every filter back to zero mean after each gradient step:

```text
W <- W - mean_{c, t}(W),     z = [ median_t(W_lin * x) ; mean_t |tanh^(3)(W_nonlin * x)| ] in R^8
```

`HierarchicalCCNN` (828 trainable parameters) attaches three conditional heads (`walking`, `posture` masked to non-walking windows, and `feeding` masked to upright non-walking windows) and composes an exact four-state distribution without post-hoc normalisation:

```text
P(Standing) = (1 - p_walk) * p_upright * (1 - p_feed)
P(Lying)    = (1 - p_walk) * (1 - p_upright)
P(Walking)  = p_walk
P(Feeding)  = (1 - p_walk) * p_upright * p_feed
```

When transferring from a binary collar checkpoint (`Kernel8CCNN`), `load_collar_encoder` copies 14 shared encoder and walking-head tensors directly into `HierarchicalCCNN`.

## Main results

<p align="center">
  <img src="assets/fig_benchmark.png" width="96%" alt="Walking transfer, transition direction, four-state validation, and window-rate sensitivity">
</p>

### 1. Chronological unseen-cow vs 20% same-day calibration (CowTail-4, five seeds `701–705`)

Replacing 20% of unseen-cow training windows per class with earlier sessions from the target cow leaves total training size unchanged while halving session-level feeding-duration error. Random 80:20 pooling is listed as a leakage reference (`99.6%` of test windows share an annotated interval with training).

| Evaluation split | Test windows (intervals) | Unseen-cow Macro-F1 | Calibrated Macro-F1 | $\Delta$ Macro-F1 | Feeding error $\sum|\text{err}|$ (min) |
|---|---:|---:|---:|---:|---:|
| `cowA` chronological | 1,110 (33) | 0.664 | **0.772** | **+0.109** | 34.54 → **15.94** (−53.9%) |
| `cowB` chronological | 905 (23) | 0.651 | **0.740** | **+0.089** | 26.25 → **11.06** (−57.9%) |
| Pooled random 80:20 *(leaky)* | 2,548 (—) | 0.903 | — | — | — |

| **Unseen vs calibrated confusion matrices** | **Session feeding-time bias & pooling cancellation** |
|:---:|:---:|
| <img src="assets/fig_confusion.png" width="96%" alt="Unseen vs calibrated four-state confusion matrices"> | <img src="assets/fig_duration.png" width="96%" alt="Session feeding-time bias and absolute error"> |

### 2. Zero-shot collar-to-tail walking transfer (`Kernel8CCNN`, 0 target labels)

| Cow | Total windows | Walking windows | Walking AP (%) | Precision @ 0.5 (%) |
|---|---:|---:|---:|---:|
| `cowA` | 6,342 | 97 | 97.95 ± 0.94 | 82.54 ± 12.92 |
| `cowB` | 5,512 | 74 | 94.35 ± 0.68 | 74.28 ± 17.10 |
| `cowC` | 328 | 20 | **99.69 ± 0.54** | **96.97 ± 5.25** |
| `cowD` | 554 | 7 | 95.63 ± 7.56 | 64.81 ± 16.19 |

### 3. Leave-one-cow-out posture-transition direction (rising vs lying down)

| Temporal view | Window (s) | MiniRocket (10k) Macro-F1 | 6-stat Logistic Macro-F1 |
|---|---:|---:|---:|
| Before onset | 2 | **0.941** | 0.874 |
| Movement core | 2 | **0.824** | 0.748 |
| After offset | 2 | **0.954** | 0.879 |
| Centred full view | 16 | **1.000** | 0.895 |

## Install

```bash
pip install git+https://github.com/jiaosir-cow/cowrepro.git
# Optional PyTorch transfer models & MiniRocket transition classifier:
pip install "cowrepro[deep,rocket] @ git+https://github.com/jiaosir-cow/cowrepro.git"
```

## CLI

```bash
# Paired chronological unseen-cow vs 20% same-day calibrated Random Forest + feeding-time error
cowrepro calibrate --data path/to/cowtail4 --out runs/calibrate

# Window duration (1.0-5.12 s) x anti-aliased sampling rate (5-50 Hz) sensitivity
cowrepro sweep --data path/to/cowtail4 --out runs/sweep.csv

# 828-parameter DCT-constrained HierarchicalCCNN (collar transfer or scratch)
cowrepro transfer --data path/to/cowtail4 --test-cow cowA --budget 0.10 --steps 1000

# Zero-shot collar-to-tail walking AP and threshold precision
cowrepro walking --data path/to/cowtail4 --weights path/to/collar_kernel8.pt

# Leave-one-cow-out posture-transition direction (rising vs lying down)
cowrepro transition --data path/to/transitions --model minirocket
```

## Python

```python
from cowrepro import CowRepro, HierarchicalCCNN, fit_hierarchy

model = CowRepro("rf").fit(X_train, y_train)          # (N, 3, 256) @ 50 Hz
probs = model.predict_proba(X_test)                   # standing, lying, walking, feeding

net, info = fit_hierarchy(X_train, y_train, X_eval=X_test, y_eval=y_test, steps=1000)
```

## Tests

```bash
python -m unittest -v tests/test_cowrepro.py
```

## Repository structure

```text
├── assets/
│   ├── company-logo.svg      # Company emblem
│   ├── cowmata-pro.svg       # COWMATA Pro brand wordmark
│   ├── fig_workflow.png      # Field acquisition, label review & RF pipeline
│   ├── fig_benchmark.png     # Transfer, transition, validation & rate sweep
│   ├── fig_confusion.png     # Unseen vs calibrated confusion matrices
│   └── fig_duration.png      # Session feeding-time bias & pooling cancellation
├── cowrepro/
│   ├── __init__.py           # Public exports (lazy PyTorch loading)
│   ├── __main__.py           # python -m cowrepro entry point
│   ├── features.py           # features32, transition_features, anti-aliased crop_resample
│   ├── models.py             # dct_basis, ZeroSumConv1d, Kernel8CCNN, HierarchicalCCNN
│   └── train.py              # CowRepro API, calibration, rate sweep, transfer & CLI
├── tests/
│   └── test_cowrepro.py      # Mathematical & functional invariant tests
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

## Data

Public tail-root acceleration windows are available at [jiaosir-cow/cowtail](https://github.com/jiaosir-cow/cowtail).

## Citation

```bibtex
@software{cowrepro_2026,
  title  = {cowrepro: Tail-Mounted IMU Behaviour Recognition, Collar-to-Tail Transfer and Same-Day Calibration},
  author = {Jiao, Tengyu and Zhang, Xiangqing and Zhang, Jianqi and Zhang, Yalong},
  year   = {2026},
  url    = {https://github.com/jiaosir-cow/cowrepro},
  note   = {MIT License}
}
```

The same record is in [`CITATION.cff`](CITATION.cff).

## License

MIT License — see [`LICENSE`](LICENSE). The company emblem, COWMATA name, and brand SVGs in [`assets/`](assets/) remain company brand assets.

## Contact

Xiangqing Zhang (corresponding author) — jiaosirty@stu.yau.edu.cn
