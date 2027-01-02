# Third-party source notices

SpatialWM distributes the source components listed below under their respective
upstream terms. The links identify the revisions used to check the licenses and
attributions. Some components are excerpts or local adaptations. Paths in the
tables are relative to `spatialwm/_vendor/` unless otherwise indicated.

## Perception, geometry and representation learning

| Component and local path | Upstream source and attribution | Included terms |
| --- | --- | --- |
| V-JEPA 2 and 2.1 · `vjepa2/` | [Meta Platforms, Inc. and affiliates](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/LICENSE) | [MIT](licenses/vjepa2.LICENSE). Data augmentation and worker initialization carry additional notices below. |
| Depth Anything 3 · `depth_anything_3/` | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/LICENSE) · Copyright 2025 ByteDance Ltd. and/or its affiliates | [Apache-2.0](licenses/Depth-Anything-3.LICENSE) |
| DINOv2 layers in `depth_anything_3/model/dinov2/` | [Meta Platforms, Inc. and affiliates](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/LICENSE) · [DA3 integration](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/dinov2) | [Apache-2.0](licenses/dinov2.LICENSE) |
| COLMAP model reader and writer · `depth_anything_3/utils/read_write_model.py` | [ETH Zurich and UNC Chapel Hill, modified by ByteDance](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/utils/read_write_model.py#L1-L31) | [BSD-3-Clause file notice](licenses/COLMAP-read-write-model.LICENSE) |
| MoGe evaluation and geometry utilities · `moge/test/`, `moge/utils/` | [Microsoft Corporation](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/LICENSE) | [Upstream license file with MIT and Apache-2.0 texts](licenses/MoGe.LICENSE) |
| MoGe's utils3d fork · `utils3d_moge/` | [EasternJournalist](https://github.com/EasternJournalist/utils3d-moge/blob/62f09d58509485564e24d5d9f6aac9ee9ebc0c37/LICENSE) · [Dependency pinned by MoGe](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/pyproject.toml) | [MIT](licenses/utils3d-moge.LICENSE) |
| timm-derived layers and augmentations · `depth_anything_3/model/`, `vjepa2/src/datasets/utils/video/` | [Ross Wightman and contributors](https://github.com/huggingface/pytorch-image-models/blob/6c1f717c88c9852b61fb08963adabe23cb2b08ca/LICENSE). See the individual headers for the original [DINO](https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/vision_transformer.py) and augmentation references. | [Apache-2.0](licenses/timm.LICENSE) |
| Worker seeding · `vjepa2/src/datasets/utils/worker_init_fn.py` | [Lightning AI team](https://github.com/Lightning-AI/pytorch-lightning/blob/a944e7744e57a5a2c13f3c73b9735edf2f71e329/src/lightning/fabric/utilities/seed.py) | [Apache-2.0](licenses/Lightning.LICENSE) |

The DINOv3 integration in `spatialwm_state/understanding/geometry.py` uses the
Transformers model API. The DINOv2 entry above covers the layers bundled with
Depth Anything 3. DINOv3 checkpoints have their own terms.

## Generation and evaluation

The two runtime trees are `spatialwm_backbone/` and `spatialwm_wm/`.
The upstream notices describe the respective upstream distributions, which
include components beyond the subset shipped here.

| Component and local path | Upstream source and attribution | Included terms |
| --- | --- | --- |
| SolarWM runtime and backend adaptations in both trees | [SolarWM](https://github.com/Junchao-cs/SolarWM/blob/a05cb19101ab52e2a0801569903dd31836dc315b/LICENSE) · Copyright 2026 SolarWM Contributors | [Apache-2.0](licenses/Apache-2.0.txt) · [SolarWM notice](licenses/SolarWM.NOTICE) |
| SolarRenderer · `spatialwm_backbone/renderer/` and its segmented attention support | [SolarRenderer](https://github.com/Enderfga/SolarRenderer/blob/fa8e6f18695552c9d9a999996b7d44db2cf11d69/LICENSE) · Copyright 2026 SolarRenderer authors | [Apache-2.0](licenses/Apache-2.0.txt) · [SolarRenderer notice](licenses/SolarRenderer.NOTICE) |
| Wan 2.2 · `backends/wan22/runtime/modeling/` in both trees | [Wan 2.2](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/LICENSE.txt) · Copyright 2024–2025 The Alibaba Wan Team Authors. The causal model includes [SolarWM's modifications](https://github.com/Junchao-cs/SolarWM/blob/a05cb19101ab52e2a0801569903dd31836dc315b/solar/backends/wan22/runtime/modeling/causal_model.py). | [Apache-2.0](licenses/Apache-2.0.txt) |
| PRoPE · `camera_prope.py` and `torch_prope.py` in both trees | [Authors of Cameras as Relative Positional Encoding](https://github.com/liruilong940607/prope/blob/4c11297761225d25258e5ec21c61e9b19ab61e38/prope/torch.py#L1-L22) | [MIT](licenses/prope.LICENSE). The adapted files retain their Apache-2.0 AND MIT headers. |
| WBench navigation parsing and reference motion · `spatialwm/wbench.py` | [LongCat](https://github.com/meituan-longcat/WBench/blob/350a4083657f5c1638bc2c7f820e0f6449635654/LICENSE) · Copyright 2026 LongCat | [MIT](licenses/WBench.LICENSE) |

These source attributions cover only the listed code. Model weights,
benchmark inputs and third-party datasets remain subject to their respective
publishers' terms.
