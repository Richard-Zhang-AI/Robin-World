"""Small filesystem, hashing and logging helpers."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import time
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def tensor_digest(tensor: Any) -> str:
    """Digest of a tensor's dtype, shape and bytes (CPU copy)."""

    import torch

    value = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    if value.dtype == torch.bfloat16:
        value = value.view(torch.int16)
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def atomic_write_json(path: str | os.PathLike[str], value: Any) -> None:
    atomic_write_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def atomic_save_safetensors(
    path: str | os.PathLike[str], tensors: Mapping[str, Any], metadata: Mapping[str, str] | None = None
) -> str:
    """Serialise, validate finiteness, write atomically; return the file sha256."""

    import torch
    from safetensors.torch import save

    for name, value in tensors.items():
        if value.is_floating_point() and not bool(torch.isfinite(value.float()).all()):
            raise FloatingPointError(f"refusing to cache non-finite tensor {name!r}")
    payload = save({k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}, metadata=dict(metadata or {}))
    atomic_write_bytes(path, payload)
    return sha256_bytes(payload)


@contextlib.contextmanager
def file_lock(path: str | os.PathLike[str], timeout: float = 3600.0) -> Iterator[None]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a+") as handle:
        deadline = time.time() + timeout
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise TimeoutError(f"lock {target} held for more than {timeout}s")
                time.sleep(0.5)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class JsonlLogger:
    """Append-only JSONL event log (rank-0 only by convention)."""

    def __init__(self, path: str | os.PathLike[str] | None, *, echo: bool | None = None) -> None:
        self.path = Path(path) if path else None
        self.echo = bool(path) if echo is None else echo
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields: Any) -> None:
        record = {"event": event, "time": time.time(), **fields}
        line = json.dumps(record, sort_keys=True, default=_json_default)
        if self.echo:
            print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def _json_default(value: Any) -> Any:
    try:
        import numpy as np
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)}")


def environment_report() -> dict[str, Any]:
    report: dict[str, Any] = {"hostname": os.uname().nodename, "pid": os.getpid()}
    try:
        import torch

        report.update(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            capability=[list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())],
            nccl=".".join(map(str, torch.cuda.nccl.version())) if torch.cuda.is_available() else None,
        )
    except Exception as exc:  # pragma: no cover
        report["torch_error"] = repr(exc)
    for name in ("diffusers", "transformers", "peft", "flash_attn", "timm", "safetensors", "numpy"):
        try:
            module = __import__(name)
            report[name] = getattr(module, "__version__", "unknown")
        except Exception:
            report[name] = None
    return report
