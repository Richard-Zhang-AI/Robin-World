<div align="center">

# SpatialWorld-R1: Unifying 3D Spatial Reasoning and World Simulation

**Ruicheng Zhang**<sup>1,*</sup>, **Zunnan Xu**<sup>2,*</sup>, **Xinyu Wang**<sup>1</sup>, **Jun Zhou**<sup>1</sup>, **Jiankang Deng**<sup>3</sup>, **Stefanos Zafeiriou**<sup>3</sup>, **Chen Change Loy**<sup>2</sup>, **Shangchen Zhou**<sup>3</sup>

<sup>1</sup>Tsinghua University &nbsp;&middot;&nbsp; <sup>2</sup>Nanyang Technological University &nbsp;&middot;&nbsp; <sup>3</sup>Imperial College London
<br>
<sub><sup>*</sup>Equal contribution.</sub>

<p>
  <a href="https://spatial-world-r1.github.io"><img src="https://img.shields.io/badge/Project%20Page-spatial--world--r1.github.io-1E3A5F?style=for-the-badge" alt="Project Page" /></a>
  <a href="https://huggingface.co/Richard-ZZZZZ/SpatialWorld-R1"><img src="https://img.shields.io/badge/Weights-Richard--ZZZZZ%2FSpatialWorld--R1-FFD21E?style=for-the-badge" alt="Hugging Face Weights" /></a>
  <a href="https://github.com/Richard-Zhang-AI/SpatialWorld-R1"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=for-the-badge" alt="GitHub Code" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2B7A5E?style=for-the-badge" alt="License" /></a>
</p>

<a href="https://spatial-world-r1.github.io/#film">
  <img src="assets/spatialworld-r1-preview.webp" alt="Play the full SpatialWorld-R1 video (2 min 8 sec) with English or Chinese captions" width="100%" />
</a>

<p>
  <a href="https://spatial-world-r1.github.io/#film"><strong>Watch the full video</strong></a> &nbsp;·&nbsp; 2:08 &nbsp;·&nbsp; English and Chinese captions
  <br>
  <a href="https://spatial-world-r1.github.io/static/video/overview/spatialworld-r1-1080.mp4?v=sw-clean-1">1080p MP4</a> &nbsp;·&nbsp;
  <a href="https://spatial-world-r1.github.io/static/video/overview/spatialworld-r1-720.mp4?v=sw-clean-1">720p MP4</a>
</p>

</div>

---

## Overview

> **First Unified Generation-and-Understanding Spatial Foundation Model on 33B H3** — SpatialWorld-R1 is the first unified model built on the 33B H3 architecture to bridge both visual generation and spatial understanding, extending H3 beyond pure video synthesis into bidirectional **world simulation**, **dense 3D geometry**, **camera perception**, and **Chain of Geometric Thought (CoGT)** spatial reasoning.

**SpatialWorld-R1** couples a 33B causal **H3** video diffusion transformer with a unified **Qwen3-VL** understanding backbone through shared geometric predictions, connecting all four spatial capabilities within a single model.

<img src="assets/teaser.png" alt="SpatialWorld-R1 Teaser" width="100%" />

### Key Highlights

- **Unified Generation & Geometry**: Built on a shared 33B **H3** DiT backbone with separate RGB and dense-geometry output heads, jointly predicting **perspective fields** ($F$), **inverse depth** ($\rho$), and **surface normals** ($N$) for uncalibrated 3D point-map lifting and multi-frame ($T{=}8$) video geometry.
- **Decoupled Camera & Physical-Time World Simulation**: Conditions generation on a **V-JEPA 2.1** predictive feature state $Z$ with independent camera and physical-time queries, enabling 4-step causal 24 fps navigation rollouts, non-sequential discrete viewpoint jumps, closed-loop camera feedback, and zero-parameter **Bullet-Time** (`freeze-observed`) synthesis.
- **Chain of Geometric Thought (CoGT)**: Feeds self-generated dense geometric maps back into the understanding branch via spatial-grounded fusion (`SGF`) as explicit 3D evidence, and applies residual-gated camera-field fitting for orientation refinement.

---

## Architecture & Model Weights

<div align="center">
  <img src="assets/architecture.png" alt="SpatialWorld-R1 Architecture" width="100%" />
</div>

All pretrained weights and routed adapters are hosted publicly at **[Richard-ZZZZZ/SpatialWorld-R1](https://huggingface.co/Richard-ZZZZZ/SpatialWorld-R1)** (`spatialworld_r1_v1_20261206`), organized into **Generation** and **Understanding** branches:

### 1. Generation Branch (H3 Backbone, 3D Geometry & World Simulation)

| Component | Path in Release | Size / Params | SHA256 (Prefix) | Role |
|---|---|---|---|---|
| **H3 33B Backbone & 24× VAE** | `backbone/H3-33B/` | 33B BF16 (~73 GB) | — | Frozen pure LoRA-free H3 DiT backbone + 24× temporal-spatial VAE & text encoder |
| **Silence Latent Cache** | `backbone/support/h3_silence_153_158_170.safetensors` | 101 KB | — | Pre-encoded stereo silence audio latent tensor (`silence_158f`) for DiT forward |
| **Single-View 1-NFE Geometry Slot** | `geometry/dense_e2e_640.safetensors` | 333.31M (636 MB) | `c7279dc8...` | 50-block routed LoRA (`rank=64`), 1-NFE posterior mean E2E at `640×864` (depth, normals, 3D points) |
| **Multi-Frame Flow Geometry Slot** | `geometry/dense_flow20_video.safetensors` | 333.31M (636 MB) | `6ec92aa8...` | 50-block routed LoRA (`rank=64`), Euler flow matching (`shift=3.0`, default `10` steps) for $T{=}8$ video & perspective fields |
| **Discrete World Modules** | `world/{predictor,bridges,pc_bridge}.pt` | ~2.0 GB total | `d5fee836...` | V-JEPA 2.1 `TrajectoryPredictor`, `StateBridges`, `PointCloudConditionBridge`, and frozen V-JEPA 2.1 weights |

> **Routed Adapter Isolation**: Geometry adapters (`dense_e2e_640` and `dense_flow20_video`) remain strictly isolated inside `DenseStream` `geometry_route()` slots—they are **never merged** into the frozen 33B H3 DiT (`generation_route()` drift `max_abs_diff == 0.0`). Bullet-Time (`freeze-observed`) introduces **zero extra LoRA or head weights**.

### 2. Understanding Branch (Multimodal Reasoning, Camera Perception & CoGT)

| Component | Path in Release | Size / Params | SHA256 (Prefix) | Role |
|---|---|---|---|---|
| **Unified Understanding Model** | `understanding/imago_understanding_final_merged.pt.part00..03` | ~68 GB (4 parts) | `dc0613b7...` | Fused Qwen3-VL layers `50..63`, DINOv3, DA3 + routed `rank=64` experts (`0..49` & vision) |
| **Understanding Loader** | `understanding/loader.py` | 4.9 KB | — | Self-contained loader for CoGT camera estimation & spatial QA |

---

## Installation & Weight Setup

### 1. Install the Package

```bash
git clone https://github.com/Richard-Zhang-AI/SpatialWorld-R1.git
cd SpatialWorld-R1
pip install -e ".[generation]"
```

### 2. Download Weights from Hugging Face

```bash
hf download Richard-ZZZZZ/SpatialWorld-R1 --local-dir ./weights
export SPATIALWORLD_R1_RELEASE_ROOT=$(pwd)/weights
export SPATIALWORLD_R1_DATA_ROOT=/path/to/benchmarks  # optional, for evaluation suites
```

Expected evaluation layout under `$SPATIALWORLD_R1_DATA_ROOT`:

```text
$SPATIALWORLD_R1_DATA_ROOT/
├── geocalib/{megadepth2k,tartanair,lamar2k}/{images.csv,images/}
├── spatial_vqa/
│   ├── cvbench_full_data/{manifest.jsonl,official_evaluator/}
│   ├── vsi_official_data/{manifest.jsonl,READY.json,official_evaluator/,native32_frames_384/}
│   ├── easi_all_images/mmsi_bench/manifest.jsonl
│   └── blink/                 # prepared by scripts/blink_val.py
├── nyuv2/
├── stagec/{clip_store,confirmation-inputs,rebench}/
├── world_stores/{re10k,puffin_traj}/
└── WBench/
```

> **Note on `understanding/imago_understanding_final_merged.pt`**: Because Hugging Face enforces a 50 GB per-file limit, the 68 GiB understanding checkpoint is hosted as four split parts (`imago_understanding_final_merged.pt.part00`–`part03`). Any `spatialworld_r1` entrypoint (or `scripts/verify_gates_1_to_3.py`) will automatically reassemble it on first load, or you may concatenate manually:
> ```bash
> cat weights/understanding/imago_understanding_final_merged.pt.part* > weights/understanding/imago_understanding_final_merged.pt
> ```

### 3. Dual `transformers` Environment Contract

| Branch / Mode | `transformers` | Entrypoints |
|---|---|---|
| **Generation & Layer-50 Prefix** | `transformers==5.12.1` | `spatialworld_r1.generation`, `spatialworld_r1.bullet_time`, `spatialworld_r1.discrete`, `spatialworld_r1.geometry`, `spatialworld_r1.understanding.load_qwen_for_generation` (`experts_disabled()`) |
| **Understanding & CoGT Evaluation** | `transformers==4.57.5` | `spatialworld_r1.understanding.load_understanding_cogt` (`understanding_loader.py::load_merged_understanding`), `scripts/eval_camera.py`, `scripts/eval_vqa.py` |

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

### Generation & 3D Geometry Benchmarks

```bash
# 1. World Simulation: WBench-158, WorldModelBench-350, Discrete Queries, Bullet-Time, Controls
torchrun --standalone --nproc_per_node=2 scripts/eval_wbench.py \
  --wbench-root $SPATIALWORLD_R1_DATA_ROOT/WBench --cases-file configs/wbench_nav_cases.txt --sp-size 2 --rank 0 --world 1
python scripts/eval_worldmodelbench.py --data-root $SPATIALWORLD_R1_DATA_ROOT --steps 6 --rank $RANK --world 16
python scripts/eval_discrete_queries.py --data-root $SPATIALWORLD_R1_DATA_ROOT --rank $RANK --world 8
torchrun --standalone --nproc_per_node=2 scripts/eval_bullet_time.py --data-root $SPATIALWORLD_R1_DATA_ROOT --worker-rank $W --worker-world 8 --sp-size 2
python scripts/eval_world_controls.py --data-root $SPATIALWORLD_R1_DATA_ROOT --store-name puffin_traj --max-clips 100 --rank $RANK --world 8

# Closed-loop camera feedback: generate, read back the camera, correct, and regenerate
python scripts/eval_world_controls.py --data-root $SPATIALWORLD_R1_DATA_ROOT --store-name puffin_traj \
  --max-clips 128 --rank 0 --world 1 --closed-loop \
  --understanding-python /path/to/understanding-env/bin/python
python scripts/eval_world_controls.py --data-root $SPATIALWORLD_R1_DATA_ROOT --store-name puffin_traj \
  --rank 0 --world 1 --closed-loop --aggregate

# 2. 3D Geometry: NYUv2-654 (FP64 ROE + DSINE) & Stage-C 5-dataset + ARKitScenes T=8
python scripts/eval_nyu654_gate4.py --data-root $SPATIALWORLD_R1_DATA_ROOT/nyuv2 --rank $RANK --world 16
python scripts/eval_nyu654_gate4.py --aggregate --world 16
python scripts/eval_stagec_gate5.py --data-root $SPATIALWORLD_R1_DATA_ROOT/stagec --rank $RANK --world 16
python scripts/eval_stagec_gate5.py --aggregate --world 16
```

WBench reads the official case files in `WBench/data/cases/` and their initial images in `WBench/data/images/`. The included `configs/wbench_nav_cases.txt` lists the 158 navigation cases. Navigation actions are converted into 24 fps camera trajectories using the depth values in `configs/wbench_init_depth.json`.

The Stage-C data directory contains `clip_store/clip-index.json` and `confirmation-inputs/plan.json`. The evaluator generates Qwen conditioning automatically. Optionally, `rebench/prefixes/rank00_of_48.pt` through `rank47_of_48.pt` can provide precomputed conditioning. The clip store and confirmation inputs include the corresponding RGB images and geometry annotations. If metadata contains absolute paths from another machine, create `path_map.json` inside `stagec/clip_store/` and `stagec/confirmation-inputs/`. Each file maps original path prefixes to directories relative to the directory containing that mapping file.

### Understanding Benchmarks (under `transformers==4.57.5`)

In the understanding environment, assemble the checkpoint once before launching multiple workers. Keep all four parts until verification finishes. Allow about 211 GiB for the release and the assembled checkpoint together.

```bash
pip install -e ".[understanding]"
python -c "from spatialworld_r1.config import ensure_understanding_checkpoint, resolve_release_paths; ensure_understanding_checkpoint(resolve_release_paths().understanding_pt)"
cp SHA256SUMS.txt "$SPATIALWORLD_R1_RELEASE_ROOT/SHA256SUMS.txt"
(cd "$SPATIALWORLD_R1_RELEASE_ROOT" && sha256sum -c SHA256SUMS.txt)
python -c "from spatialworld_r1.config import EXPECTED_SHA256, resolve_release_paths, sha256_file; p=resolve_release_paths().understanding_pt; assert sha256_file(p)==EXPECTED_SHA256['understanding']"
```

CoGT uses perspective fields, inverse depth, and normals generated by the shared H3 DiT in four denoising steps. Precompute these maps in the generation environment (`transformers==5.12.1`):

```bash
export SPATIALWORLD_R1_COGT_MAPS="$SPATIALWORLD_R1_RELEASE_ROOT/reports/cogt_maps"
python scripts/prepare_cogt_maps.py --task camera --data-root $SPATIALWORLD_R1_DATA_ROOT/geocalib
python scripts/prepare_cogt_maps.py --task vqa --data-root $SPATIALWORLD_R1_DATA_ROOT/spatial_vqa \
  --benches cvbench_full,mmsi_full
python scripts/prepare_cogt_maps.py --task vqa --data-root $SPATIALWORLD_R1_DATA_ROOT/spatial_vqa \
  --benches vsi_official --vsi-frames 32
```

Then run the understanding evaluations in the understanding environment with the same `SPATIALWORLD_R1_COGT_MAPS`:

```bash
# 3. Camera Perception: MegaDepth-2k, TartanAir-2k, LaMAR-2k
torchrun --nproc_per_node=8 scripts/eval_camera.py --data-root $SPATIALWORLD_R1_DATA_ROOT/geocalib

# 4. Spatial Reasoning: CV-Bench, VSI-Bench (32f), MMSI-Bench, BLINK
SPATIALWORLD_R1_SHARD_DIR="$(mktemp -d)" torchrun --nproc_per_node=8 scripts/eval_vqa.py --data-root $SPATIALWORLD_R1_DATA_ROOT/spatial_vqa --benches cvbench_full,mmsi_full --use-3d-hint --out reports/cv_mmsi.json
SPATIALWORLD_R1_SHARD_DIR="$(mktemp -d)" torchrun --nproc_per_node=8 scripts/eval_vqa.py --data-root $SPATIALWORLD_R1_DATA_ROOT/spatial_vqa --benches vsi_official --vsi-frames 32 --out reports/vsi.json
```

Alternatively, pass `--generation-python /path/to/generation-env/bin/python` to either understanding evaluator to generate missing maps automatically before loading the understanding model. Use `--direct-only` for camera evaluation or `--arms direct` for spatial reasoning to run only the direct predictions. `--limit N` restricts either evaluation to a small smoke test; use the same limit when precomputing maps.

#### BLINK full validation set

Evaluate all **1,901** BLINK validation questions. The example pins the [BLINK dataset](https://huggingface.co/datasets/BLINK-Benchmark/BLINK/tree/cbb5717ea541ba92bbf9a63b99972493a1a133b8) to match the [official validation answers](https://github.com/zeyofu/BLINK_Benchmark/blob/main/eval/val_answers.json). Later revisions changed Relative Reflectance. Keep the images and labels from the same revision.

```bash
BLINK_ROOT="$SPATIALWORLD_R1_DATA_ROOT/spatial_vqa/blink"
hf download BLINK-Benchmark/BLINK --repo-type dataset \
  --revision cbb5717ea541ba92bbf9a63b99972493a1a133b8 \
  --include '*/val-*.parquet' --local-dir "$BLINK_ROOT"
python scripts/blink_val.py "$BLINK_ROOT"
# Generate geometry maps with the generation environment
/path/to/generation-env/bin/python scripts/prepare_cogt_maps.py --task vqa \
  --data-root "$SPATIALWORLD_R1_DATA_ROOT/spatial_vqa" --benches blink1901
SPATIALWORLD_R1_SHARD_DIR="$(mktemp -d)" torchrun --standalone --nproc_per_node=8 scripts/eval_vqa.py \
  --data-root "$SPATIALWORLD_R1_DATA_ROOT/spatial_vqa" --benches blink1901 --out reports/blink1901.json
```

The evaluator preserves the order of the input panels and combines Direct and geometry-conditioned option log probabilities for CoGT. It reports `micro_pct`, `macro_pct`, and per-task scores.

---

## Repository Structure

```text
SpatialWorld-R1/
├── .github/workflows/               # Continuous integration checks
├── assets/                          # Figures & branding assets
├── configs/                         # Release manifest, WBench depth/case lists, and world query configs
├── spatialworld_r1/                 # Core unified Python package
│   ├── __init__.py
│   ├── backbone.py                  # Shared 33B H3 DiT + routed DenseStream adapter loader
│   ├── bullet_time.py               # Zero-parameter freeze-observed & visible-surface reprojection
│   ├── cogt.py                      # 4-step shared-DiT CoGT geometry cache & residual camera refinement
│   ├── config.py                    # Portable release paths & verified split-checkpoint assembly
│   ├── csrc/                        # C++17 surface mesh rasterizer extension
│   ├── discrete.py                  # Discrete observation query runner (V-JEPA 2.1 + StateBridges)
│   ├── feedback.py                  # Closed-loop camera perception feedback controller
│   ├── generation.py                # 4-step causal trajectory rollout & video generation
│   ├── geometry.py                  # 1-NFE & Flow-matching 3D geometry predictors
│   ├── stagec/                      # Temporal Stage-C geometry data, model wrapper, and metrics
│   ├── understanding.py             # Dual-version understanding & Layer-50 conditioning wrapper
│   ├── understanding_loader.py      # Self-contained merged understanding checkpoint loader
│   ├── wbench.py                    # Official WBench navigation parser & balanced_v5 prompt builder
│   └── _vendor/                     # Bundled self-contained inference modules
├── scripts/                         # Inference, CoGT map preparation, and benchmark evaluators
├── tests/                           # CPU unit tests
├── SHA256SUMS.txt                   # Checksums for all hosted weight files
├── LICENSE                          # Apache-2.0 License
├── pyproject.toml
└── README.md
```

### Unit Tests

Run the CPU unit tests without downloading weights:

```bash
python -m unittest discover -s tests -v
```

---

## Citation

```bibtex
@article{zhang2026spatialworldr1,
  title={SpatialWorld-R1: Unifying 3D Spatial Reasoning and World Simulation},
  author={Zhang, Ruicheng and Xu, Zunnan and Wang, Xinyu and Zhou, Jun and Deng, Jiankang and Zafeiriou, Stefanos and Loy, Chen Change and Zhou, Shangchen},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

This project builds upon **MiniMax-H3 (H3)**, **[Puffin-World](https://arxiv.org/abs/2609.04196)**, **[SolarWM](https://arxiv.org/abs/2609.02886)**, **[Qwen3-VL](https://arxiv.org/abs/2511.21631)**, **[V-JEPA 2.1](https://arxiv.org/abs/2603.14482)**, **[DINOv3](https://arxiv.org/abs/2508.10104)**, and **[GeoThinker](https://arxiv.org/abs/2602.06037)**. We thank the authors for their open-source contributions.
