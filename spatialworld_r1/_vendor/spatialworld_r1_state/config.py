"""Strict run configuration.

* YAML files may inherit with ``base: [relative.yaml, ...]`` (deep merge, later wins).
* ``${VAR}`` / ``${VAR:-default}`` are resolved from the environment; an
  unresolved variable is an error, never an empty string.
* ``--set a.b=value`` overrides are parsed as YAML scalars.
* Unknown keys and wrong types are rejected; the resolved configuration is
  hashed so every artifact can cite the exact configuration identity.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Union

import yaml

SCHEMA = "spatialworld_r1_state.run.v1"


@dataclass
class PathsConfig:
    spatialworld_r1_wm_src: str = str(Path(__file__).resolve().parents[1])
    vjepa2_root: str = ""
    h3_model_root: str = ""
    stage0p5_checkpoint: str = ""
    stage0p5_weight_source: Literal["ema", "live"] = "ema"
    h3_silence_path: str = ""
    vjepa_b_checkpoint: str = ""
    vjepa_g_checkpoint: str = ""
    store_root: str = ""
    run_root: str = ""


@dataclass
class H3Config:
    lora_mode: Literal["separate", "merged", "none"] = "separate"
    attention_backend: str = "flash"
    activation_checkpointing: bool = True
    fsdp_shard_group: Literal["world", "dp"] = "world"
    # frozen-H3 FSDP strategy: full = FULL_SHARD, grad_op = keep gathered from forward to backward, none = replicate
    fsdp_sharding: Literal["full", "grad_op", "none"] = "full"
    sequence_parallel_size: int = 2
    num_inference_steps: int = 30
    video_shift: float = 12.0
    audio_shift: float = 3.0
    anchor_noise_time: float = 0.999
    expected_blocks: int = 50
    expected_hidden: int = 5376
    tiny_config: dict = field(default_factory=dict)


@dataclass
class JepaConfig:
    context_mode: Literal["video_dup", "image"] = "video_dup"
    context_source: Literal["cache", "online"] = "cache"
    predictor_init: Literal["pretrained", "random"] = "pretrained"
    predictor_checkpointing: bool = False
    temporal_causal: bool = False
    camera_hidden: int = 256
    time_hidden: int = 128
    use_plucker: bool = True
    time_periods: list = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    mask_index: int = 0


@dataclass
class BridgeConfig:
    enabled: bool = True
    aligned_layers: list = field(default_factory=lambda: [0, 5, 10, 15, 20, 25, 30, 35, 40, 45])
    xattn_layers: list = field(default_factory=lambda: [9, 19, 29, 39])
    hint_dim: int = 768
    xattn_dim: int = 256
    xattn_heads: int = 4
    xattn_planes: int = 4
    read_scope: Literal["local", "all"] = "local"
    timestep_modulation: bool = True
    xattn_checkpoint: bool = True
    uv_frequencies: int = 8
    # sparse only: each query's descriptor (time, progress, pose rel. I0, path length) embeds its
    # tokens and modulates the aligned injections
    observation_descriptor: bool = True


@dataclass
class DataConfig:
    store_root: str = ""
    index: str = "index.jsonl"
    train_split: str = "train"
    val_split: str = "val"
    sample_ids: list = field(default_factory=list)
    max_samples: int = 0
    num_workers: int = 4
    seed: int = 42
    require_target_kind: str = "real_rgb"


@dataclass
class TrainConfig:
    stage: Literal["p10", "p20", "p30"] = "p20"
    max_steps: int = 1000
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    lr_predictor: float = 1.0e-5
    lr_adapters: float = 1.0e-4
    lr_bridges: float = 1.0e-4
    betas: list = field(default_factory=lambda: [0.9, 0.95])
    eps: float = 1.0e-8
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # "module": predictor and bridges are clipped separately (P30); "global": one norm over all.
    grad_clip_scope: Literal["module", "global"] = "module"
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1
    # Extending max_steps mid-run: from lr_extend_step the LR keeps the value it had under the old schedule
    # (max_steps = lr_extend_from) and cosine-decays from there to the floor at the new max_steps. 0 = off.
    lr_extend_step: int = 0
    lr_extend_from: int = 0
    ema_decay: float = 0.999
    save_every: int = 500
    keep_last: int = 3
    log_every: int = 10
    lambda_state: float = 1.0
    context_loss_weight: float = 0.1
    smooth_l1_beta: float = 1.0
    oracle_prob_start: float = 0.5
    oracle_decay_fraction: float = 0.1
    # Trajectory-horizon curriculum: the farthest frame that can be observed (sparse H3 stages) and the
    # farthest JEPA plane in the state loss (P20/P30) grow linearly from horizon_start_frame to 157 over
    # horizon_ramp_fraction of max_steps. 157 / 0.0 = no curriculum.
    horizon_start_frame: int = 157
    horizon_ramp_fraction: float = 0.0
    init_bridges_from: str = ""
    init_predictor_from: str = ""
    resume_from: str = ""
    max_trainable_parameters: int = 100_000_000
    seed: int = 42
    audit_frozen_every: int = 0
    fixed_noise_seed: int = -1
    eval_every: int = 0
    eval_samples: int = 4
    empty_cache_every: int = 0
    # Visual samples of fixed held-out clips (GT / baseline / state-bridged renders) at every
    # sample_every steps and at the explicit sample_steps; sample_frames empty = render.eval_frames.
    sample_every: int = 0
    sample_steps: list = field(default_factory=list)
    sample_count: int = 8
    sample_frames: list = field(default_factory=list)
    sample_inference_steps: int = 30
    sample_weights: Literal["ema", "live"] = "ema"


@dataclass
class EvalConfig:
    checkpoint: str = ""
    weights: Literal["ema", "live"] = "ema"
    modes: list = field(default_factory=lambda: ["baseline", "predicted", "oracle"])
    interventions: list = field(default_factory=list)
    num_samples: int = 4
    noise_seed: int = 42
    num_inference_steps: int = 30
    state_guidance_scale: float = 1.0
    decode_video: bool = True
    save_states_pca: bool = True


@dataclass
class PrepareConfig:
    source: Literal["raw_source", "omniworld_game"] = "raw_source"
    source_root: str = ""
    source_index: str = ""
    metadata_csv: str = ""
    max_clips: int = 0
    clips_per_scene: int = 1
    min_split_frames: int = 158
    caption_policy: Literal["source", "generic"] = "source"
    generic_caption: str = "A camera moves through the scene."
    stages: list = field(default_factory=lambda: ["h3", "jepa"])
    val_fraction: float = 0.1
    qwen_devices: list = field(default_factory=list)
    qwen_max_memory_gib: int = 40
    teacher_batch_frames: int = 64
    overwrite: bool = False
    seed: int = 42
    # Skip source splits whose cameras break the H3 magnitude guard before decoding them (the index
    # stage would exclude them anyway); a skipped split does not count towards clips_per_scene.
    camera_prefilter: bool = False


@dataclass
class RenderConfig:
    """What H3 renders: every latent of the clip (dense) or only query slots (sparse)."""

    mode: Literal["dense", "sparse"] = "dense"
    # Training query frames. Chunk starts are native latents of the cached clip; any other frame
    # needs the store's single-frame latents (frames.safetensors). all_frames draws from 1..157.
    query_frames: list = field(default_factory=lambda: [17, 34, 51, 68, 85, 102, 119, 136, 153])
    all_frames: bool = False
    queries_per_sample: int = 1
    # draw the queries of one sample from consecutive equal segments of the candidate frames
    stratified: bool = True
    eval_frames: list = field(default_factory=lambda: [51, 102, 153])
    sparse_video_shift: float = 12.0
    # H3 RoPE placement of a query: < 0 = its physical time; otherwise render it at this pixel frame's
    # RoPE time (camera and JEPA state still at the physical time).
    rope_start: float = -1.0


@dataclass
class RuntimeConfig:
    output_dir: str = ""
    run_name: str = ""
    # Weights & Biases (rank 0 only); the API key comes from WANDB_API_KEY, never from the config.
    wandb_mode: Literal["disabled", "online", "offline"] = "disabled"
    wandb_project: str = "spatialworld-r1-state"
    wandb_entity: str = ""
    wandb_group: str = ""
    wandb_tags: list = field(default_factory=list)


@dataclass
class RunConfig:
    schema: str = SCHEMA
    action: str = "train"
    paths: PathsConfig = field(default_factory=PathsConfig)
    h3: H3Config = field(default_factory=H3Config)
    jepa: JepaConfig = field(default_factory=JepaConfig)
    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    prepare: PrepareConfig = field(default_factory=PrepareConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def digest(self) -> str:
        return config_digest(self.to_dict())


class ConfigError(ValueError):
    pass


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interpolate(value: Any, where: str) -> Any:
    if isinstance(value, dict):
        return {k: _interpolate(v, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ and os.environ[name] != "":
            return os.environ[name]
        if default is not None:
            return default
        raise ConfigError(f"unresolved environment variable ${{{name}}} at {where}")

    return _ENV.sub(replace, value)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_yaml_tree(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"config inheritance cycle at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping")
    bases = raw.pop("base", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict[str, Any] = {}
    for item in bases:
        merged = _deep_merge(merged, _load_yaml_tree(path.parent / item, seen + (path,)))
    return _deep_merge(merged, raw)


def _apply_override(tree: dict[str, Any], assignment: str) -> None:
    if "=" not in assignment:
        raise ConfigError(f"override must be key=value, got {assignment!r}")
    key, raw_value = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = tree
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ConfigError(f"override {key!r} crosses a non-mapping value")
    node[parts[-1]] = yaml.safe_load(raw_value)


def _check_type(value: Any, annotation: Any, where: str) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is Any:
        return value
    if origin is Literal:
        if value not in args:
            raise ConfigError(f"{where} must be one of {args}, got {value!r}")
        return value
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for option in args:
            if option is type(None):
                continue
            try:
                return _check_type(value, option, where)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError("; ".join(errors))
    if annotation is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be a bool, got {value!r}")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be an int, got {value!r}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} must be a number, got {value!r}")
        return float(value)
    if annotation is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string, got {value!r}")
        return value
    if annotation is list or origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} must be a list, got {value!r}")
        return list(value)
    if annotation is dict or origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where} must be a mapping, got {value!r}")
        return dict(value)
    if dataclasses.is_dataclass(annotation):
        return _build(annotation, value, where)
    raise ConfigError(f"{where}: unsupported annotation {annotation!r}")


def _build(cls: type, values: Any, where: str) -> Any:
    if not isinstance(values, dict):
        raise ConfigError(f"{where} must be a mapping")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise ConfigError(f"unknown field(s) at {where}: {unknown}")
    kwargs = {}
    for name in names:
        if name in values:
            kwargs[name] = _check_type(values[name], hints[name], f"{where}.{name}")
    return cls(**kwargs)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def config_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def load_config(path: str | os.PathLike[str] | None, overrides: list[str] | None = None) -> RunConfig:
    tree: dict[str, Any] = _load_yaml_tree(Path(path)) if path else {}
    for assignment in overrides or []:
        _apply_override(tree, assignment)
    tree = _interpolate(tree, "config")
    config = _build(RunConfig, tree, "config")
    if config.schema != SCHEMA:
        raise ConfigError(f"config schema must be {SCHEMA!r}, got {config.schema!r}")
    validate(config)
    return config


def validate(config: RunConfig) -> None:
    b = config.bridge
    for name in ("aligned_layers", "xattn_layers"):
        layers = getattr(b, name)
        if any((not isinstance(i, int)) or isinstance(i, bool) or i < 0 for i in layers):
            raise ConfigError(f"bridge.{name} must be non-negative integers")
        if len(set(layers)) != len(layers):
            raise ConfigError(f"bridge.{name} contains duplicates")
    if b.xattn_dim % b.xattn_heads:
        raise ConfigError("bridge.xattn_dim must be divisible by bridge.xattn_heads")
    if not 1 <= b.xattn_planes <= 32:
        raise ConfigError("bridge.xattn_planes must be in [1,32]")
    t = config.train
    if t.stage in ("p10", "p30") and t.micro_batch_size != 1:
        raise ConfigError("H3 stages use packed micro_batch_size=1")
    if not 0.0 <= t.oracle_prob_start <= 1.0 or not 0.0 <= t.oracle_decay_fraction <= 1.0:
        raise ConfigError("oracle curriculum values must lie in [0,1]")
    if not 1 <= t.horizon_start_frame <= 157 or not 0.0 <= t.horizon_ramp_fraction <= 1.0:
        raise ConfigError("train.horizon_start_frame must be in [1,157] and train.horizon_ramp_fraction in [0,1]")
    if config.h3.sequence_parallel_size < 1:
        raise ConfigError("h3.sequence_parallel_size must be >= 1")
    if t.sample_every < 0 or t.sample_count < 1 or t.sample_inference_steps < 1:
        raise ConfigError("train.sample_every must be >= 0, train.sample_count and train.sample_inference_steps >= 1")
    if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in t.sample_steps):
        raise ConfigError("train.sample_steps must be non-negative integer steps")
    if any(isinstance(f, bool) or not isinstance(f, int) or not 0 < f < 158 for f in t.sample_frames):
        raise ConfigError("train.sample_frames must be pixel frames in (0,158)")
    if len(t.betas) != 2:
        raise ConfigError("train.betas must have two values")
    r = config.render
    if r.mode == "sparse":
        if config.h3.sequence_parallel_size != 1:
            raise ConfigError("render.mode=sparse runs without sequence parallelism (h3.sequence_parallel_size=1)")
        for name in ("query_frames", "eval_frames"):
            frames = getattr(r, name)
            if not frames or any(isinstance(f, bool) or not isinstance(f, int) or not 0 < f < 158 for f in frames):
                raise ConfigError(f"render.{name} must be non-empty pixel frames in (0,158)")
        if r.queries_per_sample < 1:
            raise ConfigError("render.queries_per_sample must be >= 1")
        if r.rope_start >= 0 and not 1.0 <= r.rope_start <= 157.0:
            raise ConfigError("render.rope_start must be < 0 (physical time) or a pixel frame in [1,157]")
    if t.stage in ("p10", "p30") and not b.enabled:
        raise ConfigError(f"train.stage={t.stage} trains the bridges; bridge.enabled must be true")
    ev = config.eval
    unknown_modes = set(ev.modes) - {"baseline", "oracle", "predicted"}
    unknown_interventions = set(ev.interventions) - {"zero", "reversed", "time_shifted", "first_plane", "shuffled"}
    if unknown_modes or unknown_interventions:
        raise ConfigError(f"unknown eval modes {sorted(unknown_modes)} / interventions {sorted(unknown_interventions)}")


def save_resolved(config: RunConfig, directory: str | os.PathLike[str]) -> Path:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    payload = {"digest": config.digest(), "config": config.to_dict()}
    path = target / "resolved-config.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


__all__ = [
    "SCHEMA",
    "BridgeConfig",
    "ConfigError",
    "DataConfig",
    "EvalConfig",
    "H3Config",
    "JepaConfig",
    "PathsConfig",
    "PrepareConfig",
    "RenderConfig",
    "RunConfig",
    "RuntimeConfig",
    "TrainConfig",
    "canonical_json",
    "config_digest",
    "load_config",
    "save_resolved",
    "validate",
]
