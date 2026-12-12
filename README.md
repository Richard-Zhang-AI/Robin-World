<div align="center">

<img src="assets/logo.png" alt="Robin-World Logo" width="110" />

# ROBIN-WORLD: Unifying 3D Spatial Reasoning and World Simulation

**Ruicheng Zhang**<sup>1,*</sup>, **Zunnan Xu**<sup>2,*</sup>, **Xinyu Wang**<sup>1</sup>, **Jun Zhou**<sup>1</sup>, **Jiankang Deng**<sup>3</sup>, **Stefanos Zafeiriou**<sup>3</sup>, **Chen Change Loy**<sup>2</sup>, **Shangchen Zhou**<sup>3</sup>

<sup>1</sup>Tsinghua University &nbsp;&middot;&nbsp; <sup>2</sup>Nanyang Technological University &nbsp;&middot;&nbsp; <sup>3</sup>Imperial College London
<br>
<sub><sup>*</sup>Equal contribution.</sub>

<p>
  <a href="https://robin-world-model.github.io"><img src="https://img.shields.io/badge/Project%20Page-robin--world--model.github.io-1E3A5F?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page" /></a>
  <a href="https://huggingface.co/Richard-ZZZZZ/Robin-World"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Richard--ZZZZZ%2FRobin--World-FFD21E?style=for-the-badge" alt="Hugging Face Weights" /></a>
  <a href="https://github.com/Richard-Zhang-AI/Robin-World"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=for-the-badge&logo=github" alt="GitHub Code" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2B7A5E?style=for-the-badge" alt="License" /></a>
</p>

<img src="assets/teaser.png" alt="Robin-World Teaser" width="100%" />

</div>

---

## Overview

**Robin-World** is a unified spatial foundation model that connects **camera perception**, **3D geometry**, **spatial reasoning**, and **world simulation** within a single shared architecture. Rather than treating geometric estimation, multimodal understanding, and visual generation as isolated models, Robin-World couples a unified visual-language backbone (**Qwen3-VL**) with a 33B causal video diffusion transformer (**SolarWM-H3**) equipped with separate RGB and dense-geometry output heads.

### Key Highlights

- **Shared Geometric Interface**: Jointly predicts **perspective fields** ($F$), **inverse depth** ($\rho$), and **surface normals** ($N$), supporting uncalibrated 3D point-map lifting and multi-frame ($T{=}8$) video geometry within one generator.
- **Chain of Geometric Thought (CoGT)**: Feeds self-generated dense geometric maps back to the language model via spatial-grounded fusion (`SGF`) as explicit 3D evidence, and applies residual-gated camera-field fitting for orientation refinement—achieving **36/36 #1** across MegaDepth, TartanAir, and LaMAR.
- **Decoupled Camera & Physical-Time World Simulation**: Conditions generation on a **V-JEPA 2.1** predictive feature state $Z$ with independent camera and physical-time queries, enabling 4-step causal 24 fps navigation rollouts (**88.4** Navi. / **96.0** Geom. on WBench, **8.45** on WorldModelBench), non-sequential discrete viewpoint jumps, closed-loop camera feedback, and zero-parameter **Bullet-Time** (`freeze-observed`) synthesis.

---

## Architecture & Model Zoo

<div align="center">
  <img src="assets/architecture.png" alt="Robin-World Architecture" width="100%" />
</div>

### Released Checkpoints & Isolation Contract

All pretrained weights and routed adapters are hosted publicly at **[Richard-ZZZZZ/Robin-World](https://huggingface.co/Richard-ZZZZZ/Robin-World)** (`robin_world_v1_20261206`):

| Component | Path in Release | Size / Params | SHA256 (Prefix) | Role |
|---|---|---|---|---|
| **Shared DiT Backbone & 24× VAE** | `backbone/SolarWM-h3-33B-stage2-memory-merged/` | 33B BF16 (~73 GB) | — | Pure LoRA-free Stage2+Memory merged generator + verified 24× VAE & text encoder |
| **Understanding Branch** | `understanding/imago_understanding_final_merged.pt` | ~68 GB | `dc0613b7...` | Fused Qwen3-VL layers `50..63`, DINOv3, DA3 + routed `rank=64` experts (`0..49` & vision) |
| **Single-View 1-NFE Geometry Slot** | `geometry/dense_e2e_640.safetensors` | 333.31M (636 MB) | `c7279dc8...` | 50-block routed LoRA (`rank=64`), 1-NFE posterior mean E2E at `640×864` (depth, normals, 3D points) |
| **Multi-Frame Flow Geometry Slot** | `geometry/dense_flow20_video.safetensors` | 333.31M (636 MB) | `6ec92aa8...` | 50-block routed LoRA (`rank=64`), Euler flow matching (`shift=3.0`, default `10` steps) for $T{=}8$ video & perspective fields |
| **Discrete World Modules** | `world/{predictor,bridges,pc_bridge}.pt` | ~2.0 GB total | `d5fee836...` | V-JEPA 2.1 `TrajectoryPredictor`, `StateBridges`, `PointCloudConditionBridge`, and frozen V-JEPA 2.1 backbone |

> **Routed Adapter Isolation**: Geometry adapters (`dense_e2e_640` and `dense_flow20_video`) remain strictly isolated inside `DenseStream` `geometry_route()` slots—they are **never merged** into the frozen 33B DiT (`generation_route()` drift `max_abs_diff == 0.0`). Bullet-Time (`freeze-observed`) introduces **zero extra LoRA or head weights**.

---

## Installation & Weight Setup

### 1. Install the Package

```bash
git clone https://github.com/Richard-Zhang-AI/Robin-World.git
cd Robin-World
pip install -e .
```

### 2. Download Weights from Hugging Face

```bash
huggingface-cli download Richard-ZZZZZ/Robin-World --local-dir ./weights
export ROBIN_RELEASE_ROOT=$(pwd)/weights
export ROBIN_DATA_ROOT=/path/to/benchmarks  # optional, for evaluation suites
```

> **Note on `understanding/imago_understanding_final_merged.pt`**: Because Hugging Face enforces a 50 GB per-file limit, the 68 GiB understanding checkpoint is hosted as four split parts (`imago_understanding_final_merged.pt.part00`–`part03`). Any `robin_world` entrypoint (or `scripts/verify_gates_1_to_3.py`) will automatically reassemble it on first load, or you may concatenate manually:
> ```bash
> cat weights/understanding/imago_understanding_final_merged.pt.part* > weights/understanding/imago_understanding_final_merged.pt
> ```

### 3. Dual `transformers` Environment Contract

Because the Layer-50 conditioning extractor and the CoGT evaluation stack rely on distinct `transformers` releases, keep two lightweight environments (or switch via `PYTHONPATH`):

| Environment | `transformers` | Entrypoints |
|---|---|---|
| **Generation & Layer-50 Prefix** | `transformers==5.12.1` | `robin_world.understanding.load_qwen_for_generation` (`encode_layer50_prefix` with `experts_disabled()`, `encode_generation_conditioning`), `robin_world.generation`, `robin_world.bullet_time`, `robin_world.discrete`, `robin_world.geometry` |
| **Camera Perception & Spatial QA** | `transformers==4.57.5` | `robin_world.understanding.load_understanding_cogt` (`understanding_loader.py::load_merged_understanding`), `scripts/eval_camera.py`, `scripts/eval_vqa.py` |

---

## Quick Start & Evaluation

### Single-Image 3D Geometry Inference

```bash
python scripts/infer_image_geometry.py \
  --image /path/to/image.jpg \
  --out-dir ./outputs/geom_demo \
  --mode flip2
```

### Integrity & Isolation Verification (Gates 1–3)

```bash
# Verifies SHA256 checksums, 0.0 generation-route drift, and exact Layer-50 prefix parity
python scripts/verify_gates_1_to_3.py
```

### Benchmark Evaluation Suite

```bash
# 1. 3D Geometry: NYUv2-654 (FP64 ROE + DSINE) & Stage-C 5-dataset + ARKitScenes T=8
python scripts/eval_nyu654_gate4.py --data-root $ROBIN_DATA_ROOT/nyuv2 --rank $RANK --world 16
python scripts/eval_nyu654_gate4.py --aggregate --world 16
python scripts/eval_stagec_gate5.py --data-root $ROBIN_DATA_ROOT/stagec --rank $RANK --world 16
python scripts/eval_stagec_gate5.py --aggregate --world 16

# 2. Camera Perception: MegaDepth-2k, TartanAir-2k, LaMAR-2k (under transformers==4.57.5)
torchrun --nproc_per_node=8 scripts/eval_camera.py --data-root $ROBIN_DATA_ROOT/geocalib

# 3. Spatial Reasoning: CV-Bench, VSI-Bench (32f), MMSI-Bench, BLINK (under transformers==4.57.5)
torchrun --nproc_per_node=8 scripts/eval_vqa.py --data-root $ROBIN_DATA_ROOT/spatial_vqa --benches cv_official,mmsi_official --use-3d-hint
torchrun --nproc_per_node=8 scripts/eval_vqa.py --data-root $ROBIN_DATA_ROOT/spatial_vqa --benches vsi_official --vsi-frames 32
torchrun --nproc_per_node=8 scripts/eval_vqa.py --data-root $ROBIN_DATA_ROOT/spatial_vqa --benches blink_p600

# 4. World Simulation: WBench-158, WorldModelBench-350, Discrete Queries, Bullet-Time, Controls
torchrun --standalone --nproc_per_node=2 scripts/eval_wbench.py \
  --wbench-root $ROBIN_DATA_ROOT/WBench --cases-file $ROBIN_DATA_ROOT/WBench/nav_cases_all.txt --sp-size 2 --rank $RANK --world 8
python scripts/eval_worldmodelbench.py --data-root $ROBIN_DATA_ROOT --steps 6 --rank $RANK --world 16
python scripts/eval_discrete_queries.py --data-root $ROBIN_DATA_ROOT --rank $RANK --world 8
torchrun --standalone --nproc_per_node=2 scripts/eval_bullet_time.py --data-root $ROBIN_DATA_ROOT --worker-rank $W --worker-world 8 --sp-size 2
python scripts/eval_world_controls.py --data-root $ROBIN_DATA_ROOT --store-name puffin_traj --max-clips 100 --rank $RANK --world 8
```

---

## Main Results

| Capability | Benchmark | Key Metrics | Robin-World |
|---|---|---|---|
| **Camera Perception** | MegaDepth / TartanAir / LaMAR (`2k` each) | Roll / Pitch / vFoV err (°) & Mean AUC@1° | **36/36 #1** (`0.24° / 0.81° / 1.57°`, `60.65%` on MegaDepth) |
| **3D Geometry** | NYUv2 (`654` test) | AbsRel / $\delta_1$ / $\text{Rel}^P$ / Normal Mean / $\le 11.25^\circ$ / $\le 30^\circ$ | `0.0278` / `0.987` / `0.0337` / `12.3°` / `68.0%` / `89.3%` |
| **Spatial Reasoning** | CV-Bench / VSI-Bench / MMSI-Bench / BLINK | Accuracy (`Direct` $\to$ `CoGT`) | `86.7→87.4%` / `73.85→76.50%` / `35.4→37.2%` / `65.67→66.67%` |
| **World Simulation** | WBench (`158` navigation cases, 4 steps) | Navi. / Geom. / Dyn. / Qual. | `88.4` / `96.0` / `98.1` / `81.2` |
| **Physics Adherence** | WorldModelBench (`350` videos, official judge) | Total / Frame / Temporal Commonsense | **`8.45`** (`0.93` / `0.94`, #1 on all 5 physics axes) |
| **Discrete Queries** | Trajectory / Cross-View (`128` clips each) | PSNR (vs. Frozen H3) / SSIM | `20.017 dB (+3.50)` / `18.245 dB (+7.74)` |
| **Camera Feedback** | Closed-Loop Editing (`128` clips, $\eta{=}0.85$) | Mean Angular Error | `9.74° → 5.66°` (`-41.9%`; GeoCalib `-41.1%`) |

---

## Repository Structure

```text
Robin-World/
├── assets/                          # Figures & branding assets
├── configs/                         # Release manifest, WBench profile, and world query YAML configs
├── robin_world/                     # Core unified Python package
│   ├── __init__.py
│   ├── backbone.py                  # Shared 33B DiT + routed DenseStream adapter loader
│   ├── bullet_time.py               # Zero-parameter freeze-observed & visible-surface reprojection
│   ├── config.py                    # Portable release paths & SHA256 contract
│   ├── csrc/                        # C++17 surface mesh rasterizer extension
│   ├── discrete.py                  # Discrete observation query runner (V-JEPA 2.1 + StateBridges)
│   ├── generation.py                # 4-step causal trajectory rollout & video generation
│   ├── geometry.py                  # 1-NFE & Flow-matching 3D geometry predictors
│   ├── understanding.py             # Dual-version understanding & Layer-50 conditioning wrapper
│   ├── understanding_loader.py      # Self-contained merged understanding checkpoint loader
│   └── _vendor/                     # Bundled self-contained inference modules
├── scripts/                         # Single-image inference & official benchmark evaluators
├── LICENSE                          # Apache-2.0 License
├── pyproject.toml
└── README.md
```

---

## Citation

```bibtex
@article{zhang2026robinworld,
  title={Robin-World: Unifying 3D Spatial Reasoning and World Simulation},
  author={Zhang, Ruicheng and Xu, Zunnan and Wang, Xinyu and Zhou, Jun and Deng, Jiankang and Zafeiriou, Stefanos and Loy, Chen Change and Zhou, Shangchen},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

Robin-World builds upon [SolarWM](https://arxiv.org/abs/2609.02886), [Qwen3-VL](https://arxiv.org/abs/2511.21631), [V-JEPA 2.1](https://arxiv.org/abs/2603.14482), [DINOv3](https://arxiv.org/abs/2508.10104), [GeoThinker](https://arxiv.org/abs/2602.06037), and [Puffin-World](https://arxiv.org/abs/2609.04196). We thank the authors for their open-source contributions.
