"""World instances and frame queries.

``world_id = SHA256(first-image hash, full-trajectory hash, caption hash,
model identity, preprocess, sampler, seed, state mode, render mode)`` — query
indices are never part of the identity and never reach the predictor.

* ``dense_v0``: generate the full clip once, then answer frame queries from it.
* ``sparse_v1``: creating a world fixes its JEPA state (computed once from the
  first frame and the whole trajectory); each observed frame is rendered on
  demand as an independent query whose noise depends only on
  ``(seed, frame)``, so observing ``x`` first never changes ``y``.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from ..config import RunConfig, canonical_json
from ..contracts import H3_PIXEL_FRAMES, JEPA_PREPROCESS_ID
from ..utils import atomic_save_safetensors, atomic_write_json, file_lock, tensor_digest

RESPONSE_FLAGS = {"render_mode": "dense_v0", "sparse_compute": False, "generated_full_clip": True}
SPARSE_FLAGS = {"render_mode": "sparse_v1", "sparse_compute": True, "generated_full_clip": False}


def worlds_root(config: RunConfig) -> Path:
    root = config.paths.run_root or config.runtime.output_dir
    return Path(root) / "worlds"


def world_spec(item: dict[str, Any], *, model_digest: str, config: RunConfig, seed: int, state_mode: str, guidance: float) -> dict[str, Any]:
    tensors = item["h3_tensors"]
    trajectory = hashlib.sha256()
    for key in ("camera_c2w", "camera_K", "source_frame_indices"):
        trajectory.update(tensor_digest(tensors[key]).encode())
    trajectory.update(str(float(item["fps"])).encode())
    sparse = config.render.mode == "sparse"
    spec = {
        "schema": "spatialworld_r1_state.world.v1",
        "asset_sample_id": item["sample_id"][0],
        "first_image_hash": hashlib.sha256((tensor_digest(tensors["anchor_latents"]) + tensor_digest(item["first_384"])).encode()).hexdigest(),
        "trajectory_hash": trajectory.hexdigest(),
        "caption_hash": tensor_digest(tensors["prompt_embeds"]),
        "model_lock_hash": model_digest,
        "preprocess": JEPA_PREPROCESS_ID,
        "sampler": {
            "steps": config.eval.num_inference_steps,
            "video_shift": config.render.sparse_video_shift if sparse else config.h3.video_shift,
            "audio_shift": config.h3.audio_shift,
            "anchor_noise_time": config.h3.anchor_noise_time,
            "guidance": float(guidance),
            "solver": "shifted-euler-data-ward",
        },
        "seed": int(seed),
        "state_mode": state_mode,
    }
    if sparse:
        spec["render_mode"] = SPARSE_FLAGS["render_mode"]
        spec["sampler"]["rope_start"] = float(config.render.rope_start)
    return spec


def world_id_of(spec: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(spec)).hexdigest()[:32]


def _save_frames(directory: Path, frames: np.ndarray) -> None:
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        tmp = directory / f".{index:04d}.jpg.tmp"
        Image.fromarray(frame).save(tmp, format="JPEG", quality=95)
        tmp.replace(directory / f"{index:04d}.jpg")


def _all_ranks(flag: bool, device: Any) -> bool:
    if not dist.is_initialized():
        return flag
    value = torch.tensor([int(flag)], device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MIN)
    return bool(value.item())


def _save_world_state(root: Path, packet: Any) -> None:
    atomic_save_safetensors(
        root / "state.safetensors",
        {"state": packet.state.float().cpu(), "valid": packet.valid.cpu(), "times": packet.times.float().cpu()},
        {"world_id": root.name, "source": packet.source, "planes": str(packet.planes)},
    )


def _create_sparse_world(runtime: Any, config: RunConfig, item: dict[str, Any], spec: dict[str, Any], root: Path) -> dict[str, Any]:
    import shutil

    from ..data.store import SampleStore

    state_mode = spec["state_mode"]
    # A plane-causal predicted state is evolved lazily: observe() computes it up to the farthest
    # observed frame and extends it later; its existing planes never change (causality).
    lazy = state_mode == "predicted" and runtime.prefix_states
    started = time.time()
    packet = None if state_mode == "none" or lazy else runtime.packets(item, [state_mode])[state_mode]
    seconds = round(time.time() - started, 2)
    payload: dict[str, Any] = {}
    if runtime.topo.is_main:
        with file_lock(root.with_suffix(".lock")):
            if not (root / "COMPLETE").is_file():
                root.mkdir(parents=True, exist_ok=True)
                if packet is not None:
                    _save_world_state(root, packet)
                store = SampleStore(config.data.store_root or config.paths.store_root)
                shutil.copyfile(store.sample(spec["asset_sample_id"]).root / "first_frame.png", root / "input_first_frame.png")
                payload = {
                    "world_id": root.name,
                    "spec": spec,
                    **SPARSE_FLAGS,
                    "oracle": state_mode == "oracle",
                    "frame_count": H3_PIXEL_FRAMES,
                    "timestamps_s": (np.arange(H3_PIXEL_FRAMES) / float(item["fps"])).tolist(),
                    "lazy_state": lazy,
                    "state_seconds": seconds,
                    "model": runtime.model_identity(),
                    "created": time.time(),
                }
                atomic_write_json(root / "world.json", payload)
                (root / "COMPLETE").write_text("ok\n")
            payload = json.loads((root / "world.json").read_text())
    if dist.is_initialized():
        dist.barrier()
    return payload


def create_world(runtime: Any, config: RunConfig, row: dict[str, Any], *, seed: int, state_mode: str) -> dict[str, Any]:
    from .runtime import write_mp4

    item = runtime.load_item(row)
    guidance = config.eval.state_guidance_scale
    spec = world_spec(item, model_digest=runtime.model_digest(), config=config, seed=seed, state_mode=state_mode, guidance=guidance)
    wid = world_id_of(spec)
    root = worlds_root(config) / wid
    if _all_ranks((root / "COMPLETE").is_file(), runtime.device):
        return json.loads((root / "world.json").read_text())
    if runtime.sparse:
        return _create_sparse_world(runtime, config, item, spec, root)
    packet = None if state_mode == "none" else runtime.packets(item, [state_mode])[state_mode]
    started = time.time()
    latents = runtime.generate(runtime.h3_batch(item), packet, seed=seed, steps=config.eval.num_inference_steps, guidance=guidance)
    seconds = round(time.time() - started, 2)
    payload: dict[str, Any] = {}
    if runtime.topo.is_main:
        with file_lock(root.with_suffix(".lock")):
            if not (root / "COMPLETE").is_file():
                frames = runtime.decode(latents)
                if frames.shape[0] != H3_PIXEL_FRAMES:
                    raise RuntimeError(f"decoded {frames.shape[0]} frames")
                atomic_save_safetensors(root / "latents.safetensors", {"latents": latents.cpu().to(torch.bfloat16)}, {"world_id": wid})
                _save_frames(root / "frames", frames)
                write_mp4(root / "video.mp4", frames, fps=float(item["fps"]))
                from PIL import Image

                Image.fromarray(item["first_384"][0].permute(1, 2, 0).numpy()).save(root / "input_first_frame_384.png")
                timestamps = (np.arange(H3_PIXEL_FRAMES) / float(item["fps"])).tolist()
                payload = {
                    "world_id": wid,
                    "spec": spec,
                    **RESPONSE_FLAGS,
                    "oracle": state_mode == "oracle",
                    "frame_count": H3_PIXEL_FRAMES,
                    "timestamps_s": timestamps,
                    "generation_seconds": seconds,
                    "model": runtime.model_identity(),
                    "created": time.time(),
                }
                atomic_write_json(root / "world.json", payload)
                (root / "COMPLETE").write_text("ok\n")
            payload = json.loads((root / "world.json").read_text())
    if dist.is_initialized():
        dist.barrier()
    return payload


def observe(config: RunConfig, world_id: str, frame_indices: list[int]) -> dict[str, Any]:
    root = worlds_root(config) / world_id
    if not (root / "COMPLETE").is_file():
        raise FileNotFoundError(f"world {world_id} does not exist or is incomplete")
    meta = json.loads((root / "world.json").read_text())
    out = []
    for index in frame_indices:
        if not 0 <= int(index) < meta["frame_count"]:
            raise ValueError(f"frame index {index} outside the dense_v0 grid [0,{meta['frame_count']})")
        out.append(
            {
                "frame_index": int(index),
                "actual_time_s": meta["timestamps_s"][int(index)],
                "path": str(root / "frames" / f"{int(index):04d}.jpg"),
                "source": "model_reconstruction",
            }
        )
    return {
        "world_id": world_id,
        **RESPONSE_FLAGS,
        "oracle": meta["oracle"],
        "observations": out,
        "input_first_frame": str(root / "input_first_frame_384.png"),
        "time_policy": "exact dense grid only; non-grid times are rejected",
    }


def read_world(config: RunConfig, world_id: str) -> dict[str, Any]:
    root = worlds_root(config) / world_id
    if not (root / "COMPLETE").is_file():
        raise FileNotFoundError(f"world {world_id} does not exist or is incomplete")
    return json.loads((root / "world.json").read_text())


def _world_packet(root: Path, meta: dict[str, Any], device: Any) -> Any:
    from safetensors.torch import load_file

    from ..contracts import StatePacket

    if meta["spec"]["state_mode"] == "none" or not (root / "state.safetensors").is_file():
        return None
    values = load_file(str(root / "state.safetensors"))
    return StatePacket(
        state=values["state"].to(device),
        valid=values["valid"].to(device),
        times=values["times"].to(device),
        source=meta["spec"]["state_mode"],
    )


def _world_state(runtime: Any, root: Path, meta: dict[str, Any], item: dict[str, Any], frames: list[int]) -> Any:
    """The world's state, extended (lazy worlds) to the planes that ``frames`` read.

    A lazy world's predictor is plane-causal and runs streaming, so a longer prefix
    reproduces the stored planes bit for bit; that is checked before the state is replaced.
    """

    stored = _world_packet(root, meta, runtime.device)
    if not meta.get("lazy_state"):
        return stored
    needed = runtime.required_planes(frames)
    have = 0 if stored is None else stored.planes
    if have >= needed:
        return stored
    packet = runtime.packets(item, ["predicted"], num_planes=needed)["predicted"]
    if stored is not None and not torch.equal(packet.state[:, :have].float(), stored.state.float()):
        raise RuntimeError("extending the world state changed its existing planes")
    if runtime.topo.is_main:
        _save_world_state(root, packet)
    if dist.is_initialized():
        dist.barrier()
    return packet


def observe_sparse(runtime: Any, config: RunConfig, world_id: str, frame_indices: list[int], *, use_cache: bool = True) -> dict[str, Any]:
    """Render the requested frames that are not cached yet, one independent query each.

    Frames are split over ranks (every rank runs the same number of FSDP
    forwards); frame 0 is the input image itself, never a reconstruction.
    """

    from PIL import Image

    from ..data.store import SampleStore

    root = worlds_root(config) / world_id
    frames = sorted({int(f) for f in frame_indices})
    # Rank 0 decides (world record, cache state, errors) so every rank runs the same forwards or raises together.
    decision: list[Any] = [None, None, None]
    if runtime.topo.is_main:
        try:
            meta = read_world(config, world_id)
            if meta.get("render_mode") != SPARSE_FLAGS["render_mode"]:
                raise ValueError(f"world {world_id} is {meta.get('render_mode')}, not a sparse world")
            bad = [f for f in frames if not 0 <= f < meta["frame_count"]]
            if bad:
                raise ValueError(f"frame indices {bad} outside [0,{meta['frame_count']})")
            missing = [f for f in frames if f != 0 and not (use_cache and (root / "frames" / f"{f:04d}.png").is_file())]
            decision = [meta, missing, None]
        except (OSError, ValueError, KeyError) as exc:
            decision = [None, None, f"{type(exc).__name__}: {exc}"]
    if dist.is_initialized():
        dist.broadcast_object_list(decision, src=0)
    meta, missing, error = decision
    if error is not None:
        raise RuntimeError(error)
    if meta["spec"]["model_lock_hash"] != runtime.model_digest():
        raise RuntimeError("the loaded model differs from the one that created this world")
    sampler = meta["spec"]["sampler"]
    if abs(float(sampler.get("anchor_noise_time", 0.999)) - runtime.core.anchor_time) > 1e-9:
        raise RuntimeError(f"world was created with anchor_noise_time={sampler.get('anchor_noise_time', 0.999)}, runtime uses {runtime.core.anchor_time}")
    rendered_now: list[int] = []
    if missing:
        rows = [r for r in SampleStore(config.data.store_root or config.paths.store_root).read_index(config.data.index)
                if r["sample_id"] == meta["spec"]["asset_sample_id"]]
        if not rows:
            raise KeyError(f"asset {meta['spec']['asset_sample_id']!r} of world {world_id} is not in the sample index")
        item = runtime.load_item(rows[0])
        packet = _world_state(runtime, root, meta, item, missing)
        world = runtime.topo.world
        for r in range(-(-len(missing) // world)):
            index = r * world + runtime.topo.rank
            frame = missing[index % len(missing)]
            latents = runtime.render_frame(
                item,
                packet,
                frame,
                seed=meta["spec"]["seed"],
                steps=sampler["steps"],
                guidance=sampler["guidance"],
                video_shift=sampler["video_shift"],
                rope_start=sampler.get("rope_start", -1.0),
            )
            if index < len(missing):
                image = runtime.decode_slots(latents)[0]
                (root / "frames").mkdir(parents=True, exist_ok=True)
                atomic_save_safetensors(root / "frames" / f"{frame:04d}.safetensors", {"latents": latents.cpu().float()}, {"frame": str(frame)})
                tmp = root / "frames" / f".{frame:04d}.png.tmp"
                Image.fromarray(image).save(tmp, format="PNG")
                tmp.replace(root / "frames" / f"{frame:04d}.png")
                rendered_now.append(frame)
        if dist.is_initialized():
            parts: list[Any] = [None] * dist.get_world_size()
            dist.all_gather_object(parts, rendered_now)
            rendered_now = [f for part in parts for f in part]
    return _sparse_payload(root, meta, frames, rendered_now)


def _sparse_payload(root: Path, meta: dict[str, Any], frames: list[int], rendered_now: list[int]) -> dict[str, Any]:
    out = []
    for frame in frames:
        out.append(
            {
                "frame_index": frame,
                "actual_time_s": meta["timestamps_s"][frame],
                "path": str(root / ("input_first_frame.png" if frame == 0 else f"frames/{frame:04d}.png")),
                "source": "input" if frame == 0 else "model_render",
            }
        )
    return {
        "world_id": root.name,
        **SPARSE_FLAGS,
        "oracle": meta["oracle"],
        "observations": out,
        "rendered_now": sorted(rendered_now),
        "time_policy": "trajectory frames 0..157; each frame is an independent query",
    }


def observe_sparse_cached(config: RunConfig, world_id: str, frame_indices: list[int]) -> dict[str, Any] | None:
    """Answer from already rendered frames, or ``None`` if any requested frame still needs rendering."""

    root = worlds_root(config) / world_id
    meta = read_world(config, world_id)
    frames = sorted({int(f) for f in frame_indices})
    if any(not 0 <= f < meta["frame_count"] for f in frames):
        raise ValueError(f"frame indices outside [0,{meta['frame_count']})")
    if any(f != 0 and not (root / "frames" / f"{f:04d}.png").is_file() for f in frames):
        return None
    return _sparse_payload(root, meta, frames, [])


def create_world_cli(config: RunConfig, *, sample_id: str, seed: int, state_mode: str) -> int:
    from ..data.store import SampleStore
    from .runtime import GenerationRuntime

    rows = [r for r in SampleStore(config.data.store_root or config.paths.store_root).read_index(config.data.index) if r["sample_id"] == sample_id]
    if not rows:
        raise KeyError(f"asset {sample_id!r} is not in the sample index")
    runtime = GenerationRuntime(config, need_predictor=state_mode == "predicted", allow_oracle_checkpoint=state_mode != "predicted")
    result = create_world(runtime, config, rows[0], seed=seed, state_mode=state_mode)
    if runtime.topo.is_main:
        flags = SPARSE_FLAGS if runtime.sparse else RESPONSE_FLAGS
        print(json.dumps({"world_id": result.get("world_id"), **flags, "oracle": result.get("oracle")}))
    return 0


def observe_cli(config: RunConfig, *, world_id: str, frame_indices: list[int], output: str) -> int:
    meta = read_world(config, world_id)
    if meta.get("render_mode") == SPARSE_FLAGS["render_mode"]:
        from .runtime import GenerationRuntime

        runtime = GenerationRuntime(
            config,
            need_predictor=bool(meta.get("lazy_state")),
            allow_oracle_checkpoint=meta["spec"]["state_mode"] != "predicted",
        )
        result = observe_sparse(runtime, config, world_id, frame_indices)
        if not runtime.topo.is_main:
            return 0
    else:
        result = observe(config, world_id, frame_indices)
    text = json.dumps(result, indent=2)
    if output:
        Path(output).write_text(text + "\n")
    print(text)
    return 0
