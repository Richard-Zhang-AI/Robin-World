# Evaluating SpatialWM

Use the [installation and run commands](../README.md#installation--weight-setup) with two independent environments. The [benchmark manifest](../configs/release_manifest.json) records results from the technical report. Inference and scoring use model outputs. Keep run reports, predictions and the exact input lists with the checkpoint revision. A limited run verifies the requested code path only.

## What the released checkpoint computes

The generation environment uses the Qwen3-VL prefix at layer 50 with routed experts disabled. The H3 transformer contains merged Stage 2 and Memory updates. Geometry inference selects a separate adapter. Each geometry checkpoint contains parameters in blocks 0–49. The checkpoint layout alone cannot determine which blocks were trainable during a given stage.

For CoGT, a four-step joint pass supplies perspective fields and surface normals. A separate one-step estimate supplies inverse depth. This sampling schedule is independent of the four denoising steps per autoregressive block used for camera-controlled video.

The understanding branch has two paths for geometric evidence.

1. Spatial-grounded fusion combines DINOv3 and DA3 features. The released Direct QA pass uses DINOv3 with the 3D path disabled. CoGT QA activates the 3D path. Both camera passes enable it.
2. The [map encoder and readouts](../spatialwm/_vendor/cogt/cogt_v6_arch.py) encode generated maps into a separate memory, with an 8 × 8 grid for one image or a 4 × 4 grid per view for multiple images. Language layers 52, 56, 60 and 63 read this memory (zero-based indices).

A Direct-to-CoGT QA comparison therefore measures the complete change in inference settings. It cannot isolate the effect of generated maps alone.

## Question answering

| Benchmark | Decoder in the released evaluator | Aggregation |
|---|---|---|
| CV-Bench | Select among the actual choices, including F where present. CoGT averages Direct and geometry-conditioned log probabilities for each option. | Weight 2D and 3D equally, using the benchmark's source groups. |
| BLINK validation | Same fusion rule, preserving the input panel order. | Average the 14 task accuracies across the complete 1,901-question split. |
| MMSI-Bench | Generate an answer independently in each pass. | Multiple-choice accuracy. |
| VSI-Bench | Generate each answer from the sampled video frames. | Use multiple-choice accuracy and numerical mean relative accuracy, grouped by task. |

Use `--save-predictions` to retain item identifiers and answers. For option scoring, the report also retains the scores used for selection. The optional `--use-3d-hint` changes the geometry-conditioned prompt for multi-image MMSI and for VSI. Leave it off for the default comparison. Record the frame count and keep the same source manifests across passes. Use a separate cache directory for each generation checkpoint.

## Camera calibration and point maps

The default camera protocol uses the same centered 512 × 512 crop for Direct and CoGT. The evaluator converts each vFoV estimate back to the full image. The last step fits a perspective field and can refine roll and pitch only. The earlier geometry-conditioned prediction can already change vFoV. A missing base prediction remains a failed prediction.

The optional `augmented` protocol includes aspect-ratio-matched crops and mirrored views. It records a separate set of predictions. Compare `sq_orig` with `cogt` in the square run, and inspect `blend_geo` for the augmented Direct estimate. Keep the protocols separate when comparing runs.

The [NYUv2 predictor](../scripts/predict_nyu654_vfov.py) uses the symmetric multi-view blend for full-frame vFoV. It consumes only the RGB image in each MoGe record. The point-map evaluator validates the predicted angles before loading the model. Each JSON key is a zero-based image index. Its value must contain `cogt_sym_blend` with roll, pitch and vertical field of view in degrees. The complete run covers indices 0 through 653. An annotated-intrinsics comparison requires `--use-gt-vfov` for both workers and aggregation.

## Simulation and scoring

- **WBench** generates videos along camera trajectories. The separate WorldModelBench score in the manifest is a paper reference. The discrete-query example uses a small set of scenes and does not score WorldModelBench videos.
- **Discrete controls** select only records explicitly marked as validation. Check the requested and actual sample counts and retain the selected IDs. The fixed three-query example differs from the variable query schedules in the report.
- **Fixed-time generation** retains the model output separately from the endpoint-aligned preview. Inspect `freeze_raw` for the generated result and `freeze_final` for the surface postprocessing before endpoint alignment. The preview is excluded from scoring. These pilot diagnostics do not establish the masked SSIM or camera error in Table 11.

## Verification scope

Gate 1 checks the understanding checkpoint and two geometry adapters. Use `SHA256SUMS.txt` for the complete list of weight files. Gate 2 compares generation-route activations with each geometry slot loaded and verifies that switching to the geometry route changes the output. Gate 3 defaults to deterministic repeatability. Supply an independent prefix and its matching image for reference parity. These checks address integrity and inference behavior. Benchmark reproduction requires the original data, evaluator versions, input selections and inference settings.
