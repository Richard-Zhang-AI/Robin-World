"""Weights & Biases tracking (rank 0); a no-op when ``runtime.wandb_mode`` is ``disabled``.

The run id is stored in the run directory, so a resumed run keeps appending to the same W&B run.
Logging errors after a successful ``init`` are reported once and never stop training.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from ..config import RunConfig


def flatten_metrics(record: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a nested record as ``prefix/key/subkey`` → float (lists become ``key/i``)."""

    out: dict[str, float] = {}

    def visit(key: str, value: Any) -> None:
        if isinstance(value, bool):
            out[key] = float(value)
        elif isinstance(value, (int, float)):
            if math.isfinite(float(value)):
                out[key] = float(value)
        elif isinstance(value, dict):
            for k, v in value.items():
                visit(f"{key}/{k}" if key else str(k), v)
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            for i, v in enumerate(value):
                visit(f"{key}/{i}", v)

    for k, v in record.items():
        visit(f"{prefix}/{k}" if prefix else str(k), v)
    return out


class Tracker:
    def __init__(self, config: RunConfig, run_dir: Path, *, is_main: bool) -> None:
        self.run = None
        self._warned = False
        r = config.runtime
        if not is_main or r.wandb_mode == "disabled":
            return
        import wandb

        id_file = run_dir / "wandb-run-id.txt"
        run_id = id_file.read_text().strip() if id_file.is_file() else wandb.util.generate_id()
        id_file.write_text(run_id + "\n")
        self.wandb = wandb
        self.run = wandb.init(
            project=r.wandb_project,
            entity=r.wandb_entity or None,
            group=r.wandb_group or None,
            name=r.run_name or run_dir.name,
            tags=[str(t) for t in r.wandb_tags] or None,
            id=run_id,
            resume="allow",
            mode=r.wandb_mode,
            dir=str(run_dir),
            config={**config.to_dict(), "config_digest": config.digest()},
        )

    @property
    def active(self) -> bool:
        return self.run is not None

    def _guard(self, fn, *args, **kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - tracking must not stop training
            if not self._warned:
                print(f"[tracking] wandb call failed, continuing without it: {exc!r}", file=sys.stderr, flush=True)
                self._warned = True

    def log(self, metrics: dict[str, Any], *, step: int, prefix: str = "") -> None:
        if self.run is None:
            return
        values = flatten_metrics(metrics, prefix)
        if values:
            self._guard(self.run.log, values, step=int(step))

    def images(self, images: dict[str, tuple[str | Path, str]], *, step: int) -> None:
        """``{key: (png_path, caption)}`` logged as W&B images at ``step``."""

        if self.run is None or not images:
            return

        def log_images() -> None:
            payload = {key: self.wandb.Image(str(path), caption=caption) for key, (path, caption) in images.items()}
            self.run.log(payload, step=int(step))

        self._guard(log_images)

    def summary(self, values: dict[str, Any]) -> None:
        if self.run is None:
            return

        def update() -> None:
            for k, v in values.items():
                self.run.summary[k] = v

        self._guard(update)

    def finish(self, exit_code: int | None = None) -> None:
        if self.run is not None:
            self._guard(self.run.finish, exit_code=exit_code)
            self.run = None
