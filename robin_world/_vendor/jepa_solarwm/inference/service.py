"""Minimal local job-queue service for dense_v0 and sparse_v1 worlds.

* binds 127.0.0.1 by default; only asset IDs from the sample index are
  accepted (no URLs or filesystem paths → no SSRF / traversal);
* one GPU job at a time; each job runs a distributed command in a subprocess
  (``scripts/launch.sh``): ``create-world`` or, for sparse worlds, ``observe``;
* ``POST /worlds`` {"sample_id", "seed", "state"} → {"job_id"}
  ``GET /jobs/<id>`` → pending/running/ready/failed (+ world_id or observations)
  ``POST /worlds/<id>/observations`` {"frame_indices": [...]} → frames + timestamps
  (dense: read from the generated clip; sparse: from cache, otherwise 202 + an
  observe job that renders only the missing frames)
  ``GET /health`` / ``GET /ready``.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..data.store import SampleStore
from .world import SPARSE_FLAGS, observe, observe_sparse_cached, read_world

_WORLD_ID = re.compile(r"^[0-9a-f]{32}$")
_REPO = Path(__file__).resolve().parents[3]


class JobQueue:
    def __init__(self, config_path: str, overrides: list[str], nproc: int) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}
        self.queue: queue.Queue[str] = queue.Queue()
        self.config_path = config_path
        self.overrides = list(overrides)
        self.nproc = nproc
        self.lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, kind: str, **args: Any) -> str:
        job_id = uuid.uuid4().hex[:16]
        with self.lock:
            self.jobs[job_id] = {"status": "pending", "kind": kind, **args}
        self.queue.put(job_id)
        return job_id

    def _command(self, name: str) -> list[str]:
        cmd = [str(_REPO / "scripts" / "launch.sh"), str(self.nproc), name, "--config", self.config_path]
        for item in self.overrides:
            cmd += ["--set", item]
        return cmd

    def _worker(self) -> None:
        while True:
            job_id = self.queue.get()
            job = self.jobs[job_id]
            job["status"] = "running"
            try:
                if job["kind"] == "create":
                    self._create(job)
                else:
                    self._observe(job)
            except Exception as exc:  # noqa: BLE001
                job.update(status="failed", error=repr(exc))

    def _create(self, job: dict[str, Any]) -> None:
        cmd = self._command("create-world") + ["--sample-id", job["sample_id"], "--seed", str(job["seed"]), "--state", job["state"]]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600, check=False)
        world = None
        for line in proc.stdout.splitlines():
            if line.startswith("{") and '"world_id"' in line:
                world = json.loads(line)
        if proc.returncode == 0 and world:
            job.update(status="ready", world_id=world["world_id"], render_mode=world["render_mode"], sparse_compute=world["sparse_compute"])
        else:
            job.update(status="failed", error=proc.stderr[-2000:])

    def _observe(self, job: dict[str, Any]) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "observations.json"
            cmd = self._command("observe") + ["--world-id", job["world_id"], "--output", str(output), "--frame-indices"]
            cmd += [str(i) for i in job["frame_indices"]]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600, check=False)
            if proc.returncode == 0 and output.is_file():
                job.update(status="ready", result=json.loads(output.read_text()))
            else:
                job.update(status="failed", error=proc.stderr[-2000:])


def serve(config: RunConfig, *, host: str, port: int, config_path: str, overrides: list[str]) -> int:
    assets = {r["sample_id"] for r in SampleStore(config.data.store_root or config.paths.store_root).read_index(config.data.index)}
    jobs = JobQueue(config_path, overrides, nproc=int(os.environ.get("JEPA_SERVICE_NPROC", "8")))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1 << 16:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                return self._send(200, {"ok": True})
            if self.path == "/ready":
                return self._send(200, {"ready": True, "assets": len(assets), "render_mode": config.render.mode})
            if self.path.startswith("/jobs/"):
                job = jobs.jobs.get(self.path.split("/")[-1])
                return self._send(200 if job else 404, job or {"error": "unknown job"})
            return self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._body()
                if self.path == "/worlds":
                    sample_id = str(body.get("sample_id", ""))
                    state = str(body.get("state", "predicted"))
                    if sample_id not in assets:
                        return self._send(400, {"error": "unknown asset id"})
                    if state not in ("predicted", "none"):
                        return self._send(400, {"error": "service exposes predicted or none (oracle is research-only)"})
                    job = jobs.submit("create", sample_id=sample_id, seed=int(body.get("seed", 0)), state=state)
                    mode = SPARSE_FLAGS["render_mode"] if config.render.mode == "sparse" else "dense_v0"
                    return self._send(202, {"job_id": job, "render_mode": mode})
                parts = self.path.strip("/").split("/")
                if len(parts) == 3 and parts[0] == "worlds" and parts[2] == "observations" and _WORLD_ID.match(parts[1]):
                    indices = [int(i) for i in body.get("frame_indices", [])][:158]
                    if read_world(config, parts[1]).get("render_mode") != SPARSE_FLAGS["render_mode"]:
                        return self._send(200, observe(config, parts[1], indices))
                    cached = observe_sparse_cached(config, parts[1], indices)
                    if cached is not None:
                        return self._send(200, cached)
                    job = jobs.submit("observe", world_id=parts[1], frame_indices=indices)
                    return self._send(202, {"job_id": job, **SPARSE_FLAGS})
                return self._send(404, {"error": "not found"})
            except (ValueError, FileNotFoundError, KeyError) as exc:
                return self._send(400, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(json.dumps({"serving": f"http://{host}:{port}", "assets": len(assets), "render_mode": config.render.mode}), flush=True)
    server.serve_forever()
    return 0
