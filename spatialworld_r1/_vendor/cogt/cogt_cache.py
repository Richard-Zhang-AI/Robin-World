"""Prepare the frozen model's aligned CoGT maps without colocating the two models."""

from collections.abc import Mapping
from contextlib import contextmanager, suppress
import gc
import hashlib
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic

import torch


MAP_NAMES = ("camera", "depth", "normal")
CACHE_VERSION = 1
GIB = 1 << 30


def _option(cfg, key):
    return cfg[key] if isinstance(cfg, Mapping) else getattr(cfg, key)


def _asset(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def _fingerprint(path):
    size = path.stat().st_size
    with path.open("rb") as source:
        head = source.read(65536)
        source.seek(max(0, size - 65536))
        tail = source.read(65536)
    return size, hashlib.sha256(head + tail).digest()


def _staged_h3(canonical, overlay):
    roots = (
        Path(""),
        Path(""),
        Path("/tmp/spatialworld_r1_wm-h3-base-20261020"),
    )
    for component in ("transformer", "vae"):
        reference = canonical / component
        selected = reference
        inputs = [path for path in reference.iterdir() if path.is_file()]
        fingerprints = {}
        for root in roots:
            candidate = root / component
            if not inputs or not all((candidate / item.name).is_file()
                                     and (candidate / item.name).stat().st_size == item.stat().st_size
                                     for item in inputs):
                continue
            if not fingerprints:
                fingerprints = {item.name: _fingerprint(item) for item in inputs}
            if all(_fingerprint(candidate / name) == value for name, value in fingerprints.items()):
                selected = candidate
                break
        (overlay / component).symlink_to(selected, target_is_directory=True)
        _cache_status("CACHE_ASSET", component=component, path=selected)
    return overlay


def _cache_path(cache_dir, key):
    if not isinstance(key, str) or not key:
        raise ValueError("CoGT map keys must be nonempty strings")
    name = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return Path(cache_dir) / (name + ".pt")


def _expected_shape(image):
    width, height = image.size
    return (1, 3 * len(MAP_NAMES), max(32, round(height / 32) * 32),
            max(32, round(width / 32) * 32))


def _image_digest(image):
    rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _validate_maps(maps, expected_shape=None):
    if (not isinstance(maps, torch.Tensor) or maps.ndim != 4 or maps.shape[:2] != (1, 9)
            or maps.shape[-1] % 32 or maps.shape[-2] % 32 or not maps.numel()
            or not maps.is_floating_point()
            or (expected_shape is not None and tuple(maps.shape) != tuple(expected_shape))
            or not torch.isfinite(maps).all().item()
            or maps.amin().item() < 0 or maps.amax().item() > 1):
        raise ValueError("Invalid or unaligned CoGT map channels")


def _read(path, key, *, image_digest=None, signature=None, expected_shape=None):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (record.get("version") != CACHE_VERSION or record.get("key") != key
            or record.get("map_names") != MAP_NAMES
            or (signature is not None and record.get("signature") != signature)
            or (image_digest is not None and record.get("image_digest") != image_digest)):
        raise ValueError(f"Wrong CoGT cache identity for {key}")
    maps = record["maps"]
    _validate_maps(maps, expected_shape)
    return maps


def read_maps(cache_dir, key, *, expected_shape=None):
    """Return the cached camera/depth/normal channels as a CPU float32 tensor."""
    return _read(_cache_path(cache_dir, key), key, expected_shape=expected_shape).float()


def _save_atomic(path, record):
    with NamedTemporaryFile(dir=path.parent, prefix=".map-", suffix=".tmp", delete=False) as temp:
        pending = Path(temp.name)
    try:
        torch.save(record, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _release_models():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cache_status(event, **fields):
    summary = " ".join(f"{name}={value}" for name, value in fields.items())
    print(f"{event} rank={os.environ.get('RANK', '0')} {summary}", flush=True)


def _free_memory(device):
    if torch.device(device).type != "cuda":
        return
    gpu_free, _ = torch.cuda.mem_get_info(device)
    meminfo = Path("/proc/meminfo")
    host_available = None
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host_available = int(line.split()[1]) * 1024
                break
    group_limits = (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
         Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    )
    pod_limit = pod_used = None
    for limit_file, usage_file in group_limits:
        if not (limit_file.is_file() and usage_file.is_file()):
            continue
        maximum = limit_file.read_text().strip()
        if maximum.isdigit():
            pod_limit = int(maximum)
            pod_used = int(usage_file.read_text().strip())
        break
    # The loader reads the frozen transformer on CPU before the GPU transfer and
    # Stage0.5 merge. These instantaneous readings help diagnose concurrent starts.
    _cache_status("CACHE_MEMORY", gpu_free_gib=round(gpu_free / GIB, 2),
                  host_available_gib=round(host_available / GIB, 2) if host_available is not None else "unknown",
                  pod_limit_gib=round(pod_limit / GIB, 2) if pod_limit is not None else "unbounded",
                  pod_used_gib=round(pod_used / GIB, 2) if pod_used is not None else "unknown")


@contextmanager
def _dense_load_slot(device):
    if torch.device(device).type != "cuda":
        yield
        return

    import fcntl

    local_rank = os.environ.get("LOCAL_RANK")
    local_rank = int(local_rank) if local_rank is not None else torch.cuda.current_device()
    slot_override = os.environ.get("COGT_DENSE_LOAD_SLOT")
    if slot_override is not None and slot_override not in ("0", "1"):
        raise ValueError("COGT_DENSE_LOAD_SLOT must be 0 or 1")
    slot = int(slot_override) if slot_override is not None else local_rank % 2
    path = Path("/tmp") / f"imago-cogt-dense-load-slot-{slot}.lock"
    _cache_status("CACHE_LOAD_SLOT", slot=slot, status="waiting")
    with path.open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            _cache_status("CACHE_LOAD_SLOT", slot=slot, status="acquired")
            _free_memory(device)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


@torch.no_grad()
def _spool_inputs(samples, spool, cfg, text_h3, device, collate):
    from spatialworld_r1_state.understanding.experts import experts_disabled
    from spatialworld_r1_state.understanding.model import H3Understanding
    from spatialworld_r1_state.understanding.train import CameraCollator

    model = H3Understanding.from_h3(
        text_h3, device=device, rank=1, alpha=1.0,
        generation_layer=int(_option(cfg, "generation_layer")), understanding_view=False,
        checkpointing=False,
    ).eval().requires_grad_(False)
    if collate is None:
        collate = CameraCollator(str(text_h3), 320, understanding_view=True, dense=True, decimals=2)
    with experts_disabled():
        for index, (_, sample, _, _, expected_shape) in enumerate(samples):
            batch = collate([sample])
            grid = batch["image_grid_thw"]
            frame = batch["frames"][0]
            if frame.dtype != torch.uint8 or tuple(frame.shape) != (3, *expected_shape[-2:]):
                raise ValueError("CoGT conditioning frame does not match QA image framing")
            prefix = model.encode_prefix(batch["pixel_values"][0], grid, hidden=True)
            condition = prefix.hidden.to(device="cpu", dtype=torch.bfloat16).contiguous()
            tags = model.prompt_tags(model.image_tokens(grid)[0])
            if condition.ndim != 3 or condition.shape[:2] != (1, tags.numel()) or not torch.isfinite(condition).all().item():
                raise ValueError("Invalid H3 Layer-50 conditioning for CoGT")
            torch.save(dict(condition=condition, tags=tags, frame=frame), spool / f"{index}.pt")
            del batch, prefix, condition, frame
            processed = index + 1
            if processed % 8 == 0 or processed == len(samples):
                _cache_status("CACHE_PROGRESS", phase="text", processed=processed,
                              pending=len(samples) - processed)
    model.experts.detach()


@torch.no_grad()
def _draw_maps(samples, spool, cfg, full_h3, stage, dense_weights, device, steps, shift, signature):
    from safetensors.torch import load_file
    from spatialworld_r1_state.understanding.dense import DenseStream

    with _dense_load_slot(device):
        dense = DenseStream.from_h3(
            full_h3, stage, device=device, attention_backend=str(_option(cfg, "attention_backend")),
            rank=int(_option(cfg, "dense_rank")), alpha=float(_option(cfg, "dense_alpha")), checkpointing=False,
        )
        dense.load_trainable_state(load_file(str(dense_weights)))
        dense.eval().requires_grad_(False)
    map_ids = dense.map_ids(MAP_NAMES)
    _cache_status("CACHE_PHASE", phase="maps", pending=len(samples))
    for index, (key, _, destination, image_digest, expected_shape) in enumerate(samples):
        path = spool / f"{index}.pt"
        inputs = torch.load(path, map_location="cpu", weights_only=True)
        frame = inputs["frame"][None].to(device=dense.device, dtype=torch.float32).div_(255.0)
        keyframe = dense.encode(frame)
        latents = dense.sample(inputs["condition"].to(dense.device), inputs["tags"], keyframe,
                              map_ids, steps=steps, shift=shift, seed=0)
        maps = torch.cat([dense.decode(latents[:, i]) for i in range(len(MAP_NAMES))], dim=1)
        _validate_maps(maps, expected_shape)
        _save_atomic(destination, dict(version=CACHE_VERSION, key=key, image_digest=image_digest,
                                       signature=signature, map_names=MAP_NAMES,
                                       maps=maps.to(device="cpu", dtype=torch.float16).contiguous()))
        del frame, keyframe, latents, maps
        path.unlink()
        processed = index + 1
        if processed % 4 == 0 or processed == len(samples):
            _cache_status("CACHE_PROGRESS", phase="maps", processed=processed,
                          pending=len(samples) - processed)


def _generate_legacy_cache(samples, device, cache_dir, cfg, h3, dense_weights, *, steps=4, collate=None, use_staged=False):
    """Generate deploy-time sketchpad inputs from image-only signals, one model at a time.

    Each sample is a unique ``(key, prepared_sample)`` pair. Sample cameras/answers
    may be collated, but only the image pixels and geometry-free prompt reach the
    frozen map generator. The full H3 tree and the frozen dense adapter come from
    the release. ``h3`` can point to a local text-only staging tree.
    """
    started = monotonic()
    text_h3 = Path(h3).resolve(strict=True)
    full_h3 = Path(_option(cfg, "h3_root")).resolve(strict=True)
    stage = Path(_option(cfg, "stage0p5_checkpoint")).resolve(strict=True)
    dense_weights = Path(dense_weights).resolve(strict=True)
    shift = float(_option(cfg, "dense_shift"))
    if type(steps) is not int or steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("Invalid CoGT sampler settings")
    if not all((full_h3 / subdir).is_dir() for subdir in ("transformer", "vae")):
        raise FileNotFoundError(f"No complete MiniMax-H3 generator at {full_h3}")
    signature = (steps, shift, int(_option(cfg, "generation_layer")),
                 str(_option(cfg, "attention_backend")), int(_option(cfg, "dense_rank")),
                 float(_option(cfg, "dense_alpha")), _asset(dense_weights), _asset(stage / "ema.pt"),
                 _asset(full_h3 / "transformer" / "config.json"),
                 _asset(full_h3 / "vae" / "config.json"),
                 _asset(full_h3 / "text_encoder" / "config.json"))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pending, paths = [], {}
    for key, sample in samples:
        destination = _cache_path(cache_dir, key)
        if key in paths:
            raise ValueError(f"Duplicate CoGT cache key: {key}")
        paths[key] = destination
        image = sample["image"]
        digest = _image_digest(image)
        shape = _expected_shape(image)
        with suppress(FileNotFoundError):
            _read(destination, key, image_digest=digest, signature=signature, expected_shape=shape)
            continue
        pending.append((key, sample, destination, digest, shape))

    if pending:
        with TemporaryDirectory(prefix="imago-cogt-", dir="/tmp") as folder:
            spool = Path(folder)
            try:
                _cache_status("CACHE_PHASE", phase="text", pending=len(pending))
                _spool_inputs(pending, spool, cfg, text_h3, device, collate)
            finally:
                _release_models()
            try:
                _cache_status("CACHE_PHASE", phase="dense", pending=len(pending))
                dense_h3 = full_h3
                if use_staged:
                    overlay = spool / "h3"
                    overlay.mkdir()
                    dense_h3 = _staged_h3(full_h3, overlay)
                _draw_maps(pending, spool, cfg, dense_h3, stage, dense_weights, device, steps, shift, signature)
            finally:
                _release_models()
    return dict(paths=paths, generated=len(pending), reused=len(paths) - len(pending),
                elapsed_seconds=round(monotonic() - started, 3))


def generate_cache(samples, device, cache_dir, cfg, h3, dense_weights, *, steps=4,
                   collate=None, use_staged=False, parent_cache_dir=None):
    """Dispatch the persisted CoGT map recipe; the original recipe stays unchanged."""
    recipe = cfg.get("cogt_map_recipe", "joint4") if isinstance(cfg, Mapping) else getattr(cfg, "cogt_map_recipe", "joint4")
    if recipe == "joint4":
        return _generate_legacy_cache(samples, device, cache_dir, cfg, h3, dense_weights,
                                      steps=steps, collate=collate, use_staged=use_staged)
    from cogt_mixed_depth_cache import RECIPE_NAME, generate_mixed_cache
    if recipe != RECIPE_NAME:
        raise ValueError(f"Unknown CoGT map recipe: {recipe}")
    return generate_mixed_cache(samples, device, cache_dir, cfg, h3, dense_weights,
                                steps=steps, collate=collate, use_staged=use_staged,
                                parent_cache_dir=parent_cache_dir)
