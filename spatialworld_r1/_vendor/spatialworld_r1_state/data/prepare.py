"""``prepare``: raw clips → H3 ``h3.158f.v1`` artifacts + JEPA caches from the same RGB.

Stages (run separately so each can use its own parallelism):

* ``video``  per clip: official VisualVAE target/anchor latents, single-frame
  latents of every frame (sparse-query targets at any trajectory frame), G
  teacher targets ``[32,576,1664]`` (plane 0 = independent I0), frozen B
  context ``[576,768]``, I0 at 384 and on the H3 canvas, cameras, timeline sidecar.
* ``frames`` only the single-frame latents, for stores prepared before they existed.
* ``prompt`` official Qwen3-VL layer-50 joint ``<Picture 1>`` + caption prompt
  (caption according to ``prepare.caption_policy``).
* ``index``  silence + encoder contract, assemble/validate ``h3.safetensors``,
  scene-level split, ``index.jsonl``.

The official codec methods (``OfficialH3Codec._video_latents`` /
``_joint_prompt``) are invoked unmodified on a lightweight codec instance.
"""

from __future__ import annotations

import io
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import RunConfig
from ..contracts import JEPA_PREPROCESS_ID, TEACHER_SPACE_ID
from ..geometry.time_grid import build_timeline
from ..upstream import ensure_spatialworld_r1_wm, upstream_lock
from ..utils import JsonlLogger, atomic_save_safetensors, atomic_write_bytes, atomic_write_json, tensor_digest
from .sources import iter_source
from .store import SampleStore, scene_split

CODEC_IDENTITY = "spatialworld-r1-state/official-minimax-h3-codec"


def _codec_shell(**attrs: Any) -> Any:
    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.official_codec import OfficialH3Codec

    codec = OfficialH3Codec.__new__(OfficialH3Codec)
    for key, value in attrs.items():
        setattr(codec, key, value)
    return codec


def _load_video_vae(root: str, device: torch.device) -> Any:
    from diffusers import AutoencoderKLMiniMaxH3

    vae = AutoencoderKLMiniMaxH3.from_pretrained(root, subfolder="vae", torch_dtype=torch.bfloat16)
    vae = vae.eval().requires_grad_(False).to(device)
    vae.set_attention_backend("native")
    return vae


def _png_bytes(frame: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(frame, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _frame_latents(codec: Any, frames: np.ndarray, device: torch.device, batch: int = 8) -> torch.Tensor:
    """Single-frame VisualVAE latents of every frame → ``[24,158,48,84]``.

    Each frame is an independent single-frame encode like the anchor, so ``[:, 0]``
    equals ``anchor_latents``.  ``[:, 17c]`` has the same posterior mean as the
    native chunk-start latent ``5c`` of the clip encode, but a different
    posterior-noise draw (the codec samples the whole tensor with one seed);
    ``_chunk_start_gap`` records how large that difference is.

    Frames are encoded ``batch`` at a time. The math is ``OfficialH3Codec._video_latents``
    per frame: each frame gets the posterior noise of a one-frame ``seed=42`` draw (what the
    official call samples for a single frame), the fp16 round and the mean/std normalisation.
    Against the per-frame official call: 92% of values bit-identical, mean |Δ| 1.3e-4 (batched
    convolution rounding, amplified by the fp16 round), 1.4x faster on H20.
    """

    from diffusers.utils.torch_utils import randn_tensor

    vae = codec.video_vae
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, -1, 1, 1, 1)
    out, noise = [], None
    with torch.inference_mode():
        for start in range(0, frames.shape[0], batch):
            pixels = torch.from_numpy(frames[start : start + batch]).to(device).permute(0, 3, 1, 2).unsqueeze(2)
            normalized = (pixels.float().div(255.0) - pixel_mean) / pixel_std
            posterior = vae.encode(normalized, return_dict=False)[0]
            if noise is None:
                noise = randn_tensor(
                    tuple(posterior.mean[:1].shape),
                    generator=torch.Generator().manual_seed(42),
                    device=posterior.parameters.device,
                    dtype=posterior.parameters.dtype,
                )
            latent = (posterior.mean + posterior.std * noise).to(torch.float16).float().cpu()
            out.append(((latent - mean) / std).to(torch.bfloat16))
    latents = torch.cat(out, dim=0)[:, :, 0].permute(1, 0, 2, 3).contiguous()
    if tuple(latents.shape) != (24, frames.shape[0], 48, 84):
        raise RuntimeError(f"single-frame latents have shape {tuple(latents.shape)}")
    return latents


def _prefetch(iterator: Any, depth: int = 2) -> Any:
    """Run a clip iterator (tar/PNG decoding, resizing) in a background thread, ``depth`` clips ahead."""

    import queue
    import threading

    items: queue.Queue = queue.Queue(maxsize=depth)
    done = object()

    def produce() -> None:
        try:
            for item in iterator:
                items.put(item)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
            items.put(exc)
        items.put(done)

    threading.Thread(target=produce, daemon=True).start()
    while True:
        item = items.get()
        if item is done:
            return
        if isinstance(item, BaseException):
            raise item
        yield item


def _chunk_start_gap(frame_latents: torch.Tensor, target: torch.Tensor) -> float:
    """Relative L2 gap between single-frame latents at chunk starts and the clip's native latents."""

    a = frame_latents[:, 0::17].float()
    b = target[:, 0::5][:, : a.shape[1]].float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _anchor_consistency(frame_latents: torch.Tensor, anchor: torch.Tensor) -> float:
    """Frame 0's single-frame latent must reproduce the stored anchor (same pixels, same codec math).

    Batched encoding rounds differently (up to ~0.1 after the fp16 round and the normalisation);
    a wrong path (pixels, normalisation, noise) differs by O(1).
    """

    diff = float((frame_latents[:, :1].float() - anchor.float()).abs().max())
    if diff > 0.25:
        raise RuntimeError(f"single-frame latent of frame 0 differs from the anchor latent (max |Δ| = {diff:.3g})")
    return diff


def _stage_done(store: SampleStore, sample_id: str, stage: str, files: list[Path]) -> bool:
    meta = store.read_meta(sample_id)
    return bool(meta.get("stages", {}).get(stage)) and all(f.is_file() for f in files)


def run_video_stage(config: RunConfig, *, rank: int, world: int, device: torch.device, log: JsonlLogger) -> int:
    from ..models.vjepa import (
        encode_context,
        encode_teacher,
        load_b_models,
        load_g_teacher,
        normalize_uint8_384,
        resize_uint8_384,
        to_jepa_pixels,
    )

    cfg = config.prepare
    store = SampleStore(config.paths.store_root)
    vae = _load_video_vae(config.paths.h3_model_root, device)
    codec = _codec_shell(video_vae=vae, device=device)
    teacher, teacher_receipt = load_g_teacher(config.paths.vjepa_g_checkpoint)
    teacher = teacher.to(device=device)
    encoder, _, b_receipt = load_b_models(config.paths.vjepa_b_checkpoint, load_predictor_weights=False)
    encoder = encoder.to(device=device)
    mode = config.jepa.context_mode
    done = 0

    def finished(sample_id: str) -> bool:
        paths = store.sample(sample_id)
        return not cfg.overwrite and _stage_done(store, sample_id, "video", [paths.video, paths.jepa, paths.first_frame, paths.frames])

    for clip in _prefetch(iter_source(cfg, rank=rank, world=world, skip=finished)):
        paths = store.sample(clip.sample_id)
        if finished(clip.sample_id):
            continue
        started = time.time()
        try:
            clip.validate()
            timeline = build_timeline(clip.fps, xattn_planes=config.bridge.xattn_planes)
            pixels = torch.from_numpy(clip.frames).permute(3, 0, 1, 2).unsqueeze(0).to(device)
            with torch.inference_mode():
                target = codec._video_latents(pixels, seed=42)[0]
                anchor = codec._video_latents(pixels[:, :, :1], seed=42)[0]
            del pixels
            if tuple(target.shape) != (24, 47, 48, 84) or tuple(anchor.shape) != (24, 1, 48, 84):
                raise RuntimeError(f"VisualVAE produced {tuple(target.shape)} / {tuple(anchor.shape)}")
            video_values = {
                "target_latents": target,
                "anchor_latents": anchor,
                "source_frame_indices": torch.from_numpy(clip.source_frame_indices.astype(np.int64)),
                "camera_c2w": torch.from_numpy(clip.c2w.astype(np.float32)),
                "camera_K": torch.from_numpy(clip.K.astype(np.float32)),
            }
            video_sha = atomic_save_safetensors(paths.video, video_values, {"format": "h3.158f.v1-video-part"})
            frame_latents = _frame_latents(codec, clip.frames, device)
            anchor_diff = _anchor_consistency(frame_latents, anchor)
            frame_latents[:, :1] = anchor
            chunk_gap = _chunk_start_gap(frame_latents, target)
            frames_sha = atomic_save_safetensors(paths.frames, {"frame_latents": frame_latents}, {"format": "h3.frame-latents.v1"})
            atomic_write_bytes(paths.first_frame, _png_bytes(clip.frames[0]))

            frames = torch.from_numpy(clip.frames)
            sampled = frames[torch.from_numpy(timeline.jepa_rgb_indices)].to(device)
            clip_pixels = to_jepa_pixels(sampled).unsqueeze(0)
            first_384 = resize_uint8_384(frames[0].to(device))
            first_norm = normalize_uint8_384(first_384[None])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                teacher_state = encode_teacher(teacher, clip_pixels, first_norm, mode)[0]
                context = encode_context(encoder, first_norm, mode)[0]
            jepa_values = {
                "teacher": teacher_state.to(torch.bfloat16),
                "teacher_valid": torch.ones(teacher_state.shape[:2], dtype=torch.uint8),
                "context_b": context.to(torch.bfloat16),
                "first_384": first_384.cpu(),
            }
            jepa_sha = atomic_save_safetensors(
                paths.jepa,
                jepa_values,
                {"teacher_space": TEACHER_SPACE_ID, "preprocess": JEPA_PREPROCESS_ID, "context_mode": mode},
            )
            store.update_meta(
                clip.sample_id,
                scene_id=clip.scene_id,
                episode_id=clip.episode_id,
                source=clip.source,
                caption_source_text=clip.caption,
                fps=clip.fps,
                frame_count=158,
                height=768,
                width=1344,
                camera_convention="c2w",
                translation_unit=clip.translation_unit,
                target_kind="real_rgb",
                jepa_teacher_space=TEACHER_SPACE_ID,
                preprocess_id=JEPA_PREPROCESS_ID,
                context_mode=mode,
                timeline=timeline.as_dict(),
                source_meta=clip.meta,
                digests={
                    "video_file_sha256": video_sha,
                    "frames_file_sha256": frames_sha,
                    "jepa_file_sha256": jepa_sha,
                    "target_latents": tensor_digest(target),
                    "teacher": tensor_digest(jepa_values["teacher"]),
                },
                models={"vjepa_teacher": teacher_receipt, "vjepa_b": b_receipt},
                frames_anchor_max_abs_diff=anchor_diff,
                frames_chunk_start_rel_l2=chunk_gap,
                stages={"video": {"time": time.time(), "seconds": round(time.time() - started, 2)}},
            )
            done += 1
            log.log("prepare_video", sample_id=clip.sample_id, seconds=round(time.time() - started, 2), rank=rank)
        except Exception as exc:  # noqa: BLE001 - recorded, never silently dropped
            store.quarantine(clip.sample_id, "video", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            log.log("prepare_error", sample_id=clip.sample_id, stage="video", error=repr(exc))
    return done


def run_frames_stage(config: RunConfig, *, rank: int, world: int, device: torch.device, log: JsonlLogger) -> int:
    """Add single-frame latents to samples whose video stage predates them (re-reads the raw source)."""

    from safetensors import safe_open

    cfg = config.prepare
    store = SampleStore(config.paths.store_root)
    wanted = {sid for sid in store.sample_ids() if store.read_meta(sid).get("stages", {}).get("video")}
    vae = _load_video_vae(config.paths.h3_model_root, device)
    codec = _codec_shell(video_vae=vae, device=device)
    done = 0
    for clip in iter_source(cfg, rank=rank, world=world):
        paths = store.sample(clip.sample_id)
        if clip.sample_id not in wanted or (paths.frames.is_file() and not cfg.overwrite):
            continue
        started = time.time()
        try:
            clip.validate()
            with safe_open(str(paths.video), framework="pt") as handle:
                anchor = handle.get_tensor("anchor_latents")
                target = handle.get_tensor("target_latents")
            frame_latents = _frame_latents(codec, clip.frames, device)
            anchor_diff = _anchor_consistency(frame_latents, anchor)
            frame_latents[:, :1] = anchor
            chunk_gap = _chunk_start_gap(frame_latents, target)
            sha = atomic_save_safetensors(paths.frames, {"frame_latents": frame_latents}, {"format": "h3.frame-latents.v1"})
            meta = store.read_meta(clip.sample_id)
            store.update_meta(
                clip.sample_id,
                digests={**meta.get("digests", {}), "frames_file_sha256": sha},
                frames_anchor_max_abs_diff=anchor_diff,
                frames_chunk_start_rel_l2=chunk_gap,
                stages={"frames": {"time": time.time(), "seconds": round(time.time() - started, 2)}},
            )
            done += 1
            log.log(
                "prepare_frames",
                sample_id=clip.sample_id,
                seconds=round(time.time() - started, 2),
                anchor_diff=anchor_diff,
                chunk_start_rel_l2=chunk_gap,
            )
        except Exception as exc:  # noqa: BLE001
            store.quarantine(clip.sample_id, "frames", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            log.log("prepare_error", sample_id=clip.sample_id, stage="frames", error=repr(exc))
    return done


def _caption(config: RunConfig, meta: dict[str, Any]) -> tuple[str, str]:
    policy = config.prepare.caption_policy
    if policy == "generic":
        return config.prepare.generic_caption, "generic_fixed"
    return str(meta.get("caption_source_text", "")), "source_clip_caption_may_describe_future"


def run_prompt_stage(config: RunConfig, *, rank: int, world: int, log: JsonlLogger) -> int:
    from PIL import Image
    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.qwen_conditioning import forensics, identity

    store = SampleStore(config.paths.store_root)
    root = Path(config.paths.h3_model_root)
    devices = [int(d) for d in (config.prepare.qwen_devices or list(range(torch.cuda.device_count())))]
    device = torch.device("cuda", devices[0])
    if forensics():
        from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        max_memory = {d: f"{config.prepare.qwen_max_memory_gib}GiB" for d in devices}
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            str(root), subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="auto", max_memory=max_memory
        ).eval().requires_grad_(False)
        tokenizer = Qwen2TokenizerFast.from_pretrained(str(root / "tokenizer"))
        processor = Qwen3VLProcessor.from_pretrained(str(root / "processor"))
        codec = _codec_shell(text_encoder=text_encoder, tokenizer=tokenizer, processor=processor, device=device, understanding_model=None)
        prompt_meta = {"caption_policy": config.prepare.caption_policy}
    else:
        from ..understanding.model import H3Understanding

        shared = H3Understanding.from_verified_generation_checkpoint(root, device=device)
        codec = _codec_shell(
            text_encoder=shared.text_encoder,
            tokenizer=shared.tokenizer,
            processor=shared.processor,
            device=device,
            understanding_model=shared,
        )
        prompt_meta = {"caption_policy": config.prepare.caption_policy, **identity(shared.generation_qwen_identity)}
    done = 0
    for ordinal, sample_id in enumerate(store.sample_ids()):
        if ordinal % world != rank:
            continue
        paths = store.sample(sample_id)
        meta = store.read_meta(sample_id)
        if not meta.get("stages", {}).get("video"):
            continue
        caption, caption_source = _caption(config, meta)
        if (
            not config.prepare.overwrite
            and _stage_done(store, sample_id, "prompt", [paths.prompt])
            and meta.get("caption_policy") == config.prepare.caption_policy
        ):
            continue
        try:
            frame = np.asarray(Image.open(paths.first_frame).convert("RGB"), dtype=np.uint8)
            with torch.inference_mode():
                hidden, tags = codec._joint_prompt(frame, caption)
            sha = atomic_save_safetensors(
                paths.prompt, {"prompt_embeds": hidden, "text_token_tags": tags}, prompt_meta
            )
            store.update_meta(
                sample_id,
                caption=caption,
                caption_source=caption_source,
                caption_policy=config.prepare.caption_policy,
                digests={**meta.get("digests", {}), "prompt_file_sha256": sha},
                stages={"prompt": {"time": time.time(), "tokens": int(tags.numel())}},
            )
            done += 1
            log.log("prepare_prompt", sample_id=sample_id, tokens=int(tags.numel()))
        except Exception as exc:  # noqa: BLE001
            store.quarantine(sample_id, "prompt", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            log.log("prepare_error", sample_id=sample_id, stage="prompt", error=repr(exc))
    return done


def _ensure_support(config: RunConfig, store: SampleStore, device: torch.device) -> dict[str, Any]:
    ensure_spatialworld_r1_wm()
    from safetensors.torch import load_file

    from spatialworld_r1_wm.backends.minimax_h3.artifacts import h3_encoder_contract, h3_silence_profile, load_silence_latents

    store.support.mkdir(parents=True, exist_ok=True)
    if config.paths.h3_silence_path and Path(config.paths.h3_silence_path).is_file() and not store.silence_path.is_file():
        values = load_file(config.paths.h3_silence_path)
        atomic_save_safetensors(store.silence_path, {"silence_158f": values["silence_158f"]}, {"source": config.paths.h3_silence_path})
    if not store.silence_path.is_file():
        from diffusers import AutoencoderKLMiniMaxH3Audio

        audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(
            config.paths.h3_model_root, subfolder="audio_vae", torch_dtype=torch.bfloat16
        ).eval().requires_grad_(False).to(device)
        audio_vae.set_attention_backend("native")
        codec = _codec_shell(audio_vae=audio_vae, device=device, _silence=None)
        with torch.inference_mode():
            silence = codec._silence_latents()
        atomic_save_safetensors(store.silence_path, {"silence_158f": silence}, {"source": "official-audiovae-zero-waveform"})
        del audio_vae
    load_silence_latents(store.silence_path)
    contract = h3_encoder_contract(encoder_identity=CODEC_IDENTITY, silence_artifact_profile=h3_silence_profile())
    atomic_write_json(store.contract_path, contract.as_dict())
    return contract.as_dict()


def run_index_stage(config: RunConfig, *, device: torch.device, log: JsonlLogger) -> int:
    ensure_spatialworld_r1_wm()
    from safetensors.torch import load_file

    from spatialworld_r1_wm.backends.minimax_h3.artifacts import (
        H3CameraFilterError,
        align_h3_camera,
        h3_encoder_contract,
        h3_silence_profile,
    )
    from spatialworld_r1_wm.preencode import validate_encoded_tensors

    from ..models.sparse import camera_guard_violations

    store = SampleStore(config.paths.store_root)
    _ensure_support(config, store, device)
    contract = h3_encoder_contract(encoder_identity=CODEC_IDENTITY, silence_artifact_profile=h3_silence_profile())
    rows = []
    excluded: dict[str, int] = {}
    for sample_id in store.sample_ids():
        paths = store.sample(sample_id)
        meta = store.read_meta(sample_id)
        stages = meta.get("stages", {})
        if not (stages.get("video") and stages.get("prompt")):
            continue
        try:
            cameras = load_file(str(paths.video))
            try:
                # SpatialWorld-R1's H3 reader rejects these clips at read time; we exclude them
                # explicitly (and record why) so training never has to skip a sample.
                align_h3_camera({"camera_c2w": cameras["camera_c2w"], "camera_K": cameras["camera_K"]})
            except H3CameraFilterError as exc:
                excluded["camera_magnitude_guard"] = excluded.get("camera_magnitude_guard", 0) + 1
                store.quarantine(sample_id, "index/camera_filter", str(exc))
                store.update_meta(sample_id, excluded_reason="camera_magnitude_guard")
                continue
            # Sparse queries can observe any frame, not only the 47 latent starts upstream checks.
            violations = camera_guard_violations(cameras["camera_c2w"])
            if violations:
                excluded["camera_magnitude_guard_any_frame"] = excluded.get("camera_magnitude_guard_any_frame", 0) + 1
                store.quarantine(sample_id, "index/camera_filter_any_frame", f"frames {violations[:8]} exceed the H3 camera guard")
                store.update_meta(sample_id, excluded_reason="camera_magnitude_guard_any_frame")
                continue
            if config.prepare.overwrite or not paths.h3.is_file() or not stages.get("index"):
                values = {**load_file(str(paths.video)), **load_file(str(paths.prompt))}
                values = {k: values[k] for k in ("target_latents", "anchor_latents", "prompt_embeds", "text_token_tags", "source_frame_indices", "camera_c2w", "camera_K")}
                validate_encoded_tensors(values, contract)
                sha = atomic_save_safetensors(paths.h3, values, {"format": "h3.158f.v1"})
                meta = store.update_meta(
                    sample_id,
                    h3_artifact="h3.safetensors",
                    digests={**meta.get("digests", {}), "h3_file_sha256": sha},
                    stages={"index": {"time": time.time()}},
                )
            split = scene_split(meta["scene_id"], config.prepare.val_fraction, config.prepare.seed)
            rows.append(
                {
                    "schema": "spatialworld_r1_state.index-row.v1",
                    "sample_id": sample_id,
                    "scene_id": meta["scene_id"],
                    "episode_id": meta.get("episode_id", ""),
                    "split": split,
                    "source": meta.get("source", ""),
                    "fps": meta["fps"],
                    "target_kind": meta.get("target_kind", "unknown"),
                    "caption_policy": meta.get("caption_policy"),
                    "context_mode": meta.get("context_mode"),
                    "h3": f"samples/{sample_id}/h3.safetensors",
                    "jepa": f"samples/{sample_id}/jepa.safetensors",
                    "meta": f"samples/{sample_id}/meta.json",
                    "digests": meta.get("digests", {}),
                }
            )
            store.update_meta(sample_id, split=split)
        except Exception as exc:  # noqa: BLE001
            store.quarantine(sample_id, "index", f"{type(exc).__name__}: {exc}")
            log.log("prepare_error", sample_id=sample_id, stage="index", error=repr(exc))
    store.write_index(rows)
    atomic_write_json(
        store.root / "store.json",
        {
            "schema": "spatialworld_r1_state.store.v1",
            "codec_identity": CODEC_IDENTITY,
            "teacher_space": TEACHER_SPACE_ID,
            "preprocess": JEPA_PREPROCESS_ID,
            "context_mode": config.jepa.context_mode,
            "caption_policy": config.prepare.caption_policy,
            "samples": len(rows),
            "splits": {s: sum(1 for r in rows if r["split"] == s) for s in ("train", "val")},
            "excluded": excluded,
            "config_digest": config.digest(),
            "upstream": upstream_lock(),
        },
    )
    log.log("prepare_index", samples=len(rows))
    return len(rows)


def run_prepare(config: RunConfig, *, stage: str, rank: int, world: int, local_rank: int) -> int:
    log = JsonlLogger(Path(config.paths.store_root) / "logs" / f"prepare-{stage}-rank{rank}.jsonl")
    if stage == "prompt":
        return run_prompt_stage(config, rank=rank, world=world, log=log)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if stage == "video":
        return run_video_stage(config, rank=rank, world=world, device=device, log=log)
    if stage == "frames":
        return run_frames_stage(config, rank=rank, world=world, device=device, log=log)
    if stage == "index":
        if rank != 0:
            return 0
        return run_index_stage(config, device=device, log=log)
    raise ValueError(f"unknown prepare stage {stage!r}")
