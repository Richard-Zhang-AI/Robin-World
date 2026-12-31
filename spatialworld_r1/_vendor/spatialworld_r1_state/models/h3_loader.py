"""Frozen H3 Stage0.5 assembly: base → LoRA-384 (EMA) → bridges → FSDP.

Order matters and is enforced:

1. strict-load the official transformer on **CPU** (never the whole 66 GB on one GPU);
2. inject the exact SpatialWorld-R1 PEFT LoRA-384 topology and strictly load the
   released Stage0.5 weights (``ema`` by default) through an audited key map;
3. freeze base + LoRA (optionally merge LoRA, recorded as a new weight identity);
4. attach the new ``state_bridges`` (the only trainable H3-side module);
5. FULL_SHARD the frozen base. All trainable/replicated parameters are FSDP
   ``ignored_states`` and are synchronised by our own reducer, never by FSDP.
"""

from __future__ import annotations

import functools
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from ..config import RunConfig
from ..geometry.time_grid import build_timeline
from ..upstream import ensure_spatialworld_r1_wm
from .bridges import StateBridges

H3_ADAPTER_CFG = {
    "type": "lora",
    "target": "block_qkvo_ffn",
    "rank": 384,
    "alpha": 384,
    "dropout": 0.0,
    "bias": "none",
    "expected_trainable_parameters": 2_075_394_048,
}

_EMA_WRAPPER_TOKENS = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.")
_EMA_ADAPTER_SUFFIX = re.compile(r"\.(lora_[AB])\.default\.weight$")


@dataclass
class H3Bundle:
    model: Any  # FSDP-wrapped (or plain) root used for forward
    transformer: Any  # the JepaSolarH3Transformer instance
    bridges: StateBridges | None
    lora: Any | None
    block_cls: Any
    receipts: dict[str, Any] = field(default_factory=dict)


def map_ema_key(key: str) -> str:
    """SpatialWorld-R1 EMA shadow key → PEFT adapter state key (only known wrapper tokens)."""

    out = key
    for token in _EMA_WRAPPER_TOKENS:
        out = out.replace(token, "")
    mapped, count = _EMA_ADAPTER_SUFFIX.subn(r".\1.weight", out)
    if count != 1:
        raise RuntimeError(f"unexpected EMA key form {key!r}")
    return mapped


def _verify_release(root: Path, path: Path, num_updates: int) -> dict[str, Any] | None:
    """Check a SpatialWorld-R1 public release (``release-manifest.json``) against the file actually loaded."""

    manifest_path = root / "release-manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sizes = {f["path"]: int(f["size"]) for f in manifest.get("files", [])}
    model = manifest.get("identity", {}).get("model", {})
    step = int(model.get("source_step", -1))
    if sizes.get(path.name) != path.stat().st_size:
        raise RuntimeError(f"{path} size {path.stat().st_size} differs from the release manifest ({sizes.get(path.name)})")
    if step >= 0 and step != num_updates:
        raise RuntimeError(f"{path} has {num_updates} EMA updates but the release is step {step}")
    return {"name": manifest.get("identity", {}).get("name"), "source_step": step, "stage": model.get("stage")}


def read_stage0p5_adapter(checkpoint: str, source: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Read released/trained Stage0.5 LoRA weights (``ema`` or ``live``) from a checkpoint dir."""

    root = Path(checkpoint)
    if not root.is_dir():
        raise FileNotFoundError(f"Stage0.5 checkpoint directory missing: {root}")
    receipt: dict[str, Any] = {"checkpoint": str(root), "weight_source": source}
    if source == "ema":
        candidates = [root / "ema.pt", root / "adapter_model_ema.safetensors"]
    elif source == "live":
        candidates = [root / "adapter.pt", root / "adapter_model.safetensors"]
    else:
        raise ValueError("weight source must be ema or live")
    path = next((c for c in candidates if c.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"no {source} adapter in {root}: tried {[c.name for c in candidates]}")
    receipt.update(file=path.name, bytes=path.stat().st_size)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        values = dict(load_file(str(path), device="cpu"))
        receipt["format"] = "safetensors"
        return values, receipt
    use_mmap = os.environ.get("JEPA_TORCH_LOAD_MMAP", "0") == "1"
    payload = torch.load(str(path), map_location="cpu", mmap=use_mmap, weights_only=True)
    if path.name == "ema.pt":
        if payload.get("schema") != "spatialworld_r1_wm.minimax-h3-ema.v1":
            raise RuntimeError(f"unsupported EMA schema {payload.get('schema')!r}")
        shadow = payload["shadow"]
        mapped: dict[str, torch.Tensor] = {}
        for key, value in shadow.items():
            new = map_ema_key(key)
            if new in mapped:
                raise RuntimeError(f"EMA key collision at {new!r}")
            mapped[new] = value
        receipt.update(
            format="spatialworld_r1_wm_ema",
            ema_decay=float(payload.get("decay", 0.0)),
            ema_num_updates=int(payload.get("num_updates", 0)),
        )
        receipt["release"] = _verify_release(root, path, receipt["ema_num_updates"])
        return mapped, receipt
    state = payload["state"]
    receipt.update(format="spatialworld_r1_wm_adapter", metadata_rank=payload.get("metadata", {}).get("rank"))
    return dict(state), receipt


def _load_lora(lora: Any, values: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    expected = dict(lora.parameter_by_key)
    if set(values) != set(expected):
        raise RuntimeError(
            "Stage0.5 adapter keys differ from the PEFT topology: "
            f"missing={sorted(set(expected) - set(values))[:6]} extra={sorted(set(values) - set(expected))[:6]}"
        )
    casts: dict[str, int] = {}
    converted = {}
    for key, param in expected.items():
        value = values[key]
        if tuple(value.shape) != tuple(param.shape):
            raise RuntimeError(f"Stage0.5 adapter shape mismatch at {key}: {tuple(value.shape)} vs {tuple(param.shape)}")
        if value.dtype != param.dtype:
            casts[f"{value.dtype}->{param.dtype}"] = casts.get(f"{value.dtype}->{param.dtype}", 0) + 1
        converted[key] = value.to(dtype=param.dtype)
    lora.load_state_dict(converted, broadcast=False)
    return {"tensors": len(converted), "dtype_casts": casts}


def build_bridges(config: RunConfig, *, num_blocks: int, hidden: int) -> StateBridges:
    b = config.bridge
    timeline = build_timeline(24.0, xattn_planes=b.xattn_planes)
    return StateBridges(
        num_blocks=num_blocks,
        hidden=hidden,
        aligned_layers=b.aligned_layers,
        xattn_layers=b.xattn_layers,
        h3_from_jepa=timeline.h3_from_jepa,
        nearest_planes=timeline.h3_nearest_planes,
        hint_dim=b.hint_dim,
        xattn_dim=b.xattn_dim,
        xattn_heads=b.xattn_heads,
        read_scope=b.read_scope,
        timestep_modulation=b.timestep_modulation,
        xattn_checkpoint=b.xattn_checkpoint,
        uv_frequencies=b.uv_frequencies,
        descriptor_dim=bridge_descriptor_dim(config),
    )


def bridge_descriptor_dim(config: RunConfig) -> int:
    """Observation descriptors exist only for sparse queries (dense documents have no isolated observations)."""

    from .sparse import descriptor_dim

    if config.bridge.observation_descriptor and config.render.mode == "sparse":
        return descriptor_dim(config.jepa.time_periods)
    return 0


def wrap_frozen_fsdp(
    model: torch.nn.Module,
    *,
    local_rank: int,
    block_cls: type[torch.nn.Module],
    fp32_units: Iterable[torch.nn.Module],
    replicated: Iterable[torch.nn.Parameter],
    replicated_modules: Iterable[torch.nn.Module],
    activation_checkpointing: bool,
    shard_group: str,
    expected_blocks: int,
    sharding: str = "full",
) -> torch.nn.Module:
    """FULL_SHARD a frozen H3 (derived from upstream ``wrap_h3_fsdp``)."""

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
    from torch.distributed.fsdp import BackwardPrefetch, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from spatialworld_r1_wm.backends.minimax_h3.distributed import get_dp_group

    device = torch.device("cuda", local_rank)
    replicated = tuple(replicated)
    for module in replicated_modules:
        module.to(device)
    with torch.no_grad():
        for parameter in replicated:
            if parameter.device != device:
                parameter.data = parameter.data.to(device)
    if not dist.is_initialized() or dist.get_world_size() == 1:
        if activation_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing()
        elif activation_checkpointing:
            inner = _inner_transformer(model)
            inner.enable_gradient_checkpointing()
        return model.to(device)
    frozen_managed = [
        p for p in model.parameters() if id(p) not in {id(q) for q in replicated} and p.requires_grad
    ]
    if shard_group == "world" and frozen_managed:
        raise RuntimeError("world-group sharding requires every FSDP-managed parameter to be frozen")
    standalone_ids = {id(module) for module in fp32_units}

    def policy(module: torch.nn.Module, recurse: bool, nonwrapped_numel: int) -> bool:
        del nonwrapped_numel
        if recurse:
            return True
        return isinstance(module, block_cls) or id(module) in standalone_ids

    wrapped = FSDP(
        model,
        auto_wrap_policy=policy,
        sharding_strategy={"full": ShardingStrategy.FULL_SHARD, "grad_op": ShardingStrategy.SHARD_GRAD_OP, "none": ShardingStrategy.NO_SHARD}[sharding],
        mixed_precision=MixedPrecision(param_dtype=None, reduce_dtype=torch.float32, buffer_dtype=None),
        cpu_offload=None,
        device_id=local_rank,
        use_orig_params=True,
        forward_prefetch=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        sync_module_states=False,
        process_group=None if shard_group == "world" else get_dp_group(),
        limit_all_gathers=True,
        ignored_states=list(replicated) or None,
    )
    if activation_checkpointing:
        apply_activation_checkpointing(
            wrapped,
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda module: isinstance(module, block_cls),
        )
        blocks = sum(isinstance(module, block_cls) for module in wrapped.modules())
        if blocks != expected_blocks:
            raise RuntimeError(f"activation checkpointing expected {expected_blocks} blocks, got {blocks}")
    return wrapped


def _inner_transformer(model: Any) -> Any:
    from .h3_extension import JepaSolarH3Transformer

    for module in model.modules():
        if isinstance(module, JepaSolarH3Transformer):
            return module
    raise RuntimeError("JepaSolarH3Transformer not found in the wrapped model")


def load_frozen_h3(config: RunConfig, *, local_rank: int, with_bridges: bool) -> H3Bundle:
    ensure_spatialworld_r1_wm()
    from spatialworld_r1_wm.backends.minimax_h3.lora import inject_h3_lora
    from spatialworld_r1_wm.backends.minimax_h3.optional import validate_parameter_dtypes
    from spatialworld_r1_wm.backends.minimax_h3.runtime import _base_model_load_receipt

    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

    from .h3_extension import JepaSolarH3Transformer

    h3cfg = config.h3
    receipts: dict[str, Any] = {}
    if h3cfg.tiny_config:
        transformer = JepaSolarH3Transformer.from_config(dict(h3cfg.tiny_config))
        transformer = transformer.to(torch.bfloat16)
        for owner in ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out", "rope"):
            getattr(transformer, owner).float()
        receipts["base"] = {"tiny_config": dict(h3cfg.tiny_config)}
    else:
        root = config.paths.h3_model_root
        if not root:
            raise RuntimeError("paths.h3_model_root is required")
        merged_backbone = None
        if os.environ.get("H3_USE_LEGACY_STAGE0P5", "0") != "1":
            for cand in (
                os.environ.get("H3_MERGED_BACKBONE_ROOT", ""),
                str(root),
                str(Path(root).parent / "H3-33B"),
            ):
                if cand and (Path(cand) / "transformer" / "diffusion_pytorch_model.safetensors.index.json").is_file():
                    merged_backbone = cand
                    break
        load_root = merged_backbone or root
        transformer = JepaSolarH3Transformer.strict_from_pretrained(
            load_root,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            device_map=None,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        validate_parameter_dtypes(transformer)
        model_cfg = {"architecture": "minimax-h3-33b", "transformer_subfolder": "transformer"}
        receipts["base"] = _base_model_load_receipt(model_cfg, transformer)
        receipts["base"]["path"] = str(Path(load_root) / "transformer")
        if merged_backbone is not None:
            receipts["base"]["merged_backbone"] = str(merged_backbone)
    num_blocks = len(transformer.transformer_blocks)
    hidden = int(transformer.config.hidden_size)
    if not h3cfg.tiny_config and (num_blocks != h3cfg.expected_blocks or hidden != h3cfg.expected_hidden):
        raise RuntimeError(f"H3 has {num_blocks} blocks / hidden {hidden}; expected {h3cfg.expected_blocks}/{h3cfg.expected_hidden}")
    transformer.set_attention_backend(h3cfg.attention_backend)
    transformer.train().requires_grad_(False)

    root_model: Any = transformer
    lora = None
    if h3cfg.lora_mode != "none" and not receipts.get("base", {}).get("merged_backbone"):
        if h3cfg.tiny_config:
            raise RuntimeError("the SpatialWorld-R1 LoRA topology requires the full 50-block H3")
        root_model, lora = inject_h3_lora(transformer, H3_ADAPTER_CFG, base_identity=receipts["base"])
        values, adapter_receipt = read_stage0p5_adapter(
            config.paths.stage0p5_checkpoint, config.paths.stage0p5_weight_source
        )
        adapter_receipt.update(_load_lora(lora, values))
        del values
        for parameter in lora.parameters:
            parameter.requires_grad_(False)
        receipts["stage0p5_adapter"] = adapter_receipt
        if h3cfg.lora_mode == "merged":
            root_model = root_model.merge_and_unload()
            lora = None
            receipts["stage0p5_adapter"]["merged_into_base"] = True
    elif receipts.get("base", {}).get("merged_backbone"):
        receipts["stage0p5_adapter"] = {
            "mode": "merged_stage2_memory",
            "backbone": receipts["base"]["merged_backbone"],
            "merged_into_base": True,
        }
    if any(p.requires_grad for p in root_model.parameters()):
        raise RuntimeError("H3 base/LoRA parameters must be frozen before bridges are attached")

    bridges = None
    if with_bridges and config.bridge.enabled:
        torch.manual_seed(int(config.train.seed) + 7919)
        bridges = build_bridges(config, num_blocks=num_blocks, hidden=hidden).float()
        transformer.add_module("state_bridges", bridges)
    replicated = []
    if lora is not None:
        replicated.extend(lora.parameters)
    if bridges is not None:
        replicated.extend(bridges.parameters())
    fp32_units = tuple(
        functools.reduce(getattr, owner.split("."), transformer)
        for owner in ("proj_in", "audio_proj_in", "time_embedder.linear_1", "time_embedder.linear_2", "proj_out", "audio_proj_out")
    )
    model = wrap_frozen_fsdp(
        root_model,
        local_rank=local_rank,
        block_cls=MiniMaxH3TransformerBlock,
        fp32_units=fp32_units,
        replicated=replicated,
        replicated_modules=[bridges] if bridges is not None else [],
        activation_checkpointing=h3cfg.activation_checkpointing,
        shard_group=h3cfg.fsdp_shard_group,
        expected_blocks=num_blocks,
        sharding=h3cfg.fsdp_sharding,
    )
    if bridges is not None and dist.is_initialized():
        with torch.no_grad():
            for parameter in bridges.parameters():
                dist.broadcast(parameter.data, src=0)
    receipts["bridges"] = (
        {"parameters": sum(p.numel() for p in bridges.parameters()), "aligned": list(bridges.aligned_layers), "xattn": list(bridges.xattn_layers)}
        if bridges is not None
        else None
    )
    receipts["fsdp_shard_group"] = h3cfg.fsdp_shard_group
    receipts["fsdp_sharding"] = h3cfg.fsdp_sharding
    receipts["world_size"] = dist.get_world_size() if dist.is_initialized() else 1
    return H3Bundle(model=model, transformer=transformer, bridges=bridges, lora=lora, block_cls=MiniMaxH3TransformerBlock, receipts=receipts)


def frozen_parameter_audit(bundle: H3Bundle, trainable: Iterable[torch.nn.Parameter]) -> dict[str, Any]:
    allowed = {id(p) for p in trainable}
    bad = [name for name, p in bundle.model.named_parameters() if p.requires_grad and id(p) not in allowed]
    if bad:
        raise RuntimeError(f"frozen H3 parameters require grad: {bad[:8]}")
    return {"frozen_ok": True, "checked": sum(1 for _ in bundle.model.parameters())}


def env_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))
