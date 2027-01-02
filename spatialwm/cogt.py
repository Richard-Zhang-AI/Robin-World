"""Chain of Geometric Thought maps from the shared H3 DiT (joint four-step field and normals, one-step depth)."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import EXPECTED_SHA256, REPO_ROOT, ReleasePaths, ensure_runtime_paths

RECIPE = "h3-joint4-depth1-shift3-512-v1"


def image_key(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    h = hashlib.sha256(f"{RECIPE}:{EXPECTED_SHA256['dense_flow20_video']}:{rgb.width}x{rgb.height}:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def default_cache_dir(paths: ReleasePaths, cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    if os.environ.get("SPATIALWM_COGT_MAPS"):
        return Path(os.environ["SPATIALWM_COGT_MAPS"])
    return paths.release_root / "reports" / "cogt_maps"


def _atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def prepare_image(image: Image.Image, max_side: int = 512) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = float(max_side) / max(w, h)
    size = (max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32))
    return rgb if size == rgb.size else rgb.resize(size, Image.Resampling.BICUBIC)


@torch.no_grad()
def generate_map_cache(
    images: Iterable[Image.Image],
    cache_dir: str | Path,
    paths: ReleasePaths,
    device: torch.device | str = "cuda:0",
) -> int:
    """Generate and cache missing maps. Conditioning must run under transformers 5.12.1."""
    ensure_runtime_paths()
    from spatialwm_state.understanding.cogt import field_fit_residual
    from spatialwm_state.understanding.cogt_sampling import sample_mixed_maps
    from spatialwm_state.understanding.maps import read_camera

    from .backbone import SpatialWMGeometryBackbone
    from .understanding import encode_layer50_prefix, load_qwen_for_generation

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    with tempfile.TemporaryDirectory(prefix=".cogt-", dir=cache_dir) as tmp:
        spool = Path(tmp)
        pending: dict[str, Path] = {}
        for image in images:
            key = image_key(image)
            if key not in pending and not (cache_dir / f"{key}.pt").is_file():
                p = spool / f"{key}.png"
                prepare_image(image).save(p)
                pending[key] = p
        if not pending:
            return 0

        print(f"[CoGT] Encoding {len(pending)} images ...", flush=True)
        qwen = load_qwen_for_generation(device=device, paths=paths, strict_tf_version=True)
        for key, p in pending.items():
            with Image.open(p) as im:
                hidden, tags = encode_layer50_prefix(qwen, im.convert("RGB"))
            torch.save((hidden.cpu(), tags.cpu()), spool / f"{key}.prefix")
        del qwen, hidden, tags
        gc.collect()
        torch.cuda.empty_cache()

        print(f"[CoGT] Generating joint four-step maps and one-step depth for {len(pending)} images ...", flush=True)
        backbone = SpatialWMGeometryBackbone(device=device, adapter_slot="dense_flow20_video", paths=paths)
        dense = backbone.dense
        for i, (key, p) in enumerate(pending.items(), start=1):
            hidden, tags = torch.load(spool / f"{key}.prefix", map_location="cpu", weights_only=True)
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB")).copy()
            frame = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32) / 255.0
            kf = dense.encode(frame, seed=42)
            maps = sample_mixed_maps(dense, hidden[None].to(device), tags.to(device), kf, shift=3.0).float()
            if not bool(torch.isfinite(maps).all()):
                raise RuntimeError(f"Non-finite CoGT geometry for image {key}")
            maps = maps.clamp(0.0, 1.0)
            camera = read_camera(maps[:, :3])
            residual = field_fit_residual(maps[:, :3], camera)
            _atomic_save(
                {
                    "recipe": RECIPE,
                    "key": key,
                    "steps": 4,
                    "depth_steps": 1,
                    "maps": maps[0].to(device="cpu", dtype=torch.float16).contiguous(),
                    "camera": camera[0].float().cpu(),
                    "residual": float(residual[0]),
                },
                cache_dir / f"{key}.pt",
            )
            (spool / f"{key}.prefix").unlink(missing_ok=True)
            del kf, maps, frame
            if i % 20 == 0 or i == len(pending):
                print(f"[CoGT] generated {i}/{len(pending)}", flush=True)
        del dense, backbone
        gc.collect()
        torch.cuda.empty_cache()
    return len(pending)


def gravity_rotation(roll: float, pitch: float) -> torch.Tensor:
    """Camera-to-gravity-aligned rotation (OpenCV axes) for the given roll and pitch."""
    theta = math.radians(-float(roll))
    p = math.radians(float(pitch))
    c, s = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(p), math.sin(p)
    unroll = torch.tensor([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    unpitch = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return unpitch @ unroll


def _estimate_translation(
    a: Image.Image,
    b: Image.Image,
    da: torch.Tensor,
    db: torch.Tensor,
    ka: torch.Tensor,
    kb: torch.Tensor,
    ra: torch.Tensor,
    rb: torch.Tensor,
) -> torch.Tensor:
    """Estimate camera translation from image correspondences and generated depth."""
    import cv2

    ga = np.asarray(a.convert("L"))
    gb = np.asarray(b.convert("L"))
    orb = cv2.ORB_create(nfeatures=1000)
    pa, fa = orb.detectAndCompute(ga, None)
    pb, fb = orb.detectAndCompute(gb, None)
    zero = torch.zeros(3)
    if fa is None or fb is None or len(pa) < 8 or len(pb) < 8:
        return zero
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(fa, fb, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 8:
        return zero

    def lift(points, image, depth, k, rot):
        uv = np.asarray(points, dtype=np.float32)
        u = torch.from_numpy(uv[:, 0] / image.width)
        v = torch.from_numpy(uv[:, 1] / image.height)
        h, w = depth.shape
        x = (u * w).long().clamp(0, w - 1)
        y = (v * h).long().clamp(0, h - 1)
        z = depth[y, x]
        p = torch.stack(((u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z), dim=-1)
        return p @ rot.T

    xa = lift([pa[m.queryIdx].pt for m in good], a, da, ka, ra)
    xb = lift([pb[m.queryIdx].pt for m in good], b, db, kb, rb)
    delta = xa - xb
    t = delta.median(dim=0).values
    err = (delta - t).norm(dim=-1)
    keep = err <= err.median().clamp_min(1e-6) * 2.0 + 1e-6
    return delta[keep].median(dim=0).values.clamp(-10.0, 10.0)


def refine_camera(base, field_camera, residual: float) -> list[float] | None:
    """Residual-gated fusion of roll and pitch with the fitted perspective field."""
    # An orientation correction cannot supply a missing understanding-path vFoV.
    if base is None or len(base) != 3 or not all(map(math.isfinite, base)) or not 0 < base[2] < 180:
        return None
    out = [float(x) for x in base]
    if field_camera is None or not math.isfinite(float(residual)):
        return out
    if not all(math.isfinite(float(x)) for x in field_camera):
        return out
    weight = 0.25 * max(0.0, 1.0 - float(residual) / 0.015)
    if weight <= 0.0:
        return out
    roll_delta = (float(field_camera[0]) - out[0] + 180.0) % 360.0 - 180.0
    pitch_delta = float(field_camera[1]) - out[1]
    if abs(roll_delta) <= 5.0:
        out[0] = (out[0] + weight * roll_delta + 180.0) % 360.0 - 180.0
    if abs(pitch_delta) <= 5.0:
        out[1] = out[1] + weight * pitch_delta
    return out


class CoGTMaps:
    """Read cached DiT maps and convert them to the understanding model's memory format."""

    def __init__(self, cache_dir: str | Path):
        ensure_runtime_paths()
        self.cache_dir = Path(cache_dir)

    def load(self, image: Image.Image) -> dict:
        key = image_key(image)
        path = self.cache_dir / f"{key}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing CoGT geometry map {path}. Run scripts/prepare_cogt_maps.py in the generation "
                "environment (transformers==5.12.1), or pass --generation-python to generate maps automatically."
            )
        rec = torch.load(path, map_location="cpu", weights_only=True)
        if rec.get("recipe") != RECIPE or rec.get("key") != key or rec.get("steps") != 4:
            raise ValueError(f"Invalid CoGT geometry cache entry: {path}")
        return rec

    @torch.no_grad()
    def pack(self, images: list[Image.Image], *, camera: bool = False, save_max_side: int = 320) -> dict:
        from cogt_v5_gen_maps import _norm_disp
        from spatialwm_state.understanding.maps import FIELD_RANGE, camera_rays
        from spatialwm_state.understanding.teacher import image_depth, image_normals

        records = [self.load(im) for im in images]
        w0, h0 = images[0].size
        s = float(save_max_side) / max(h0, w0)
        oh = max(64, round(h0 * s / 32) * 32)
        ow = max(64, round(w0 * s / 32) * 32)

        depths, cams, intrinsics, rotations = [], [], [], []
        for im, rec in zip(images, records):
            cam = rec["camera"].float().clone()
            if not bool(torch.isfinite(cam).all()):
                raise ValueError("Non-finite camera fitted to CoGT perspective field")
            cam[2] = cam[2].clamp(5.0, 170.0)
            cams.append(cam)
            h, w = rec["maps"].shape[-2:]
            fy = 0.5 / math.tan(math.radians(float(cam[2])) / 2.0)
            intrinsics.append(torch.tensor([[fy * h / w, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]]))
            rho = image_depth(rec["maps"][None, 3:6].float())
            rho = F.interpolate(rho[:, None], size=(oh, ow), mode="bilinear", align_corners=False)[0, 0]
            depths.append((3.2 / (rho + 0.08)).clamp(0.35, 25.0))
            rotations.append(gravity_rotation(float(cam[0]), float(cam[1])))

        depth = torch.stack(depths)
        k_count = len(images)
        extrinsics = torch.zeros(k_count, 3, 4)
        packed, stats = [], torch.zeros(k_count, 8)
        position = torch.zeros(3)
        for i, (im, rec) in enumerate(zip(images, records)):
            rel = rotations[0].T @ rotations[i]
            if i > 0:
                prev_rel = rotations[0].T @ rotations[i - 1]
                position = position + _estimate_translation(
                    images[i - 1], im, depth[i - 1], depth[i],
                    intrinsics[i - 1], intrinsics[i], prev_rel, rel,
                )
            extrinsics[i, :, :3] = rel
            extrinsics[i, :, 3] = position

            rays = camera_rays(cams[i][None, 2], oh, ow)[0]
            rays_w = F.normalize(rays @ rel.T, dim=-1)
            n = image_normals(rec["maps"][None, 6:9].float())[0]
            n = F.interpolate(n.permute(2, 0, 1)[None], size=(oh, ow), mode="bilinear", align_corners=False)[0]
            n = n.permute(1, 2, 0)
            n_cv = torch.stack((n[..., 0], -n[..., 1], -n[..., 2]), dim=-1) @ rel.T
            n_gl = F.normalize(torch.stack((n_cv[..., 0], -n_cv[..., 1], -n_cv[..., 2]), dim=-1), dim=-1)
            packed.append((
                (0.5 + FIELD_RANGE * rays_w).permute(2, 0, 1),
                (0.5 + FIELD_RANGE * n_gl).permute(2, 0, 1),
            ))
            stats[i, :5] = torch.quantile(depth[i].flatten(), torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])).clamp(0, 30)
            stats[i, 5] = float(cams[i][2]) / 90.0
            stats[i, 6] = float(position.norm())
            stats[i, 7] = math.acos(max(-1.0, min(1.0, 0.5 * (float(torch.trace(rel)) - 1.0))))

        surface = torch.ones_like(depth, dtype=torch.bool)
        d_shared = _norm_disp(depth, surface, shared=True)
        d_local = _norm_disp(depth, surface, shared=False)
        d_log = (torch.log1p(depth) / math.log1p(25.0 if camera else 12.0)).clamp(0.0, 1.0)
        out = []
        for i in range(k_count):
            if camera:
                ys = (torch.arange(oh, dtype=torch.float32) + 0.5) / float(oh) - 0.5
                slope = (ys / intrinsics[i][1, 1]).view(oh, 1).expand(oh, ow)
                d_ch = torch.stack((d_shared[i], d_log[i], 0.5 + 0.4 * torch.tanh(slope)))
                stats[i, 6] = float(cams[i][0]) / 45.0
                stats[i, 7] = float(cams[i][1]) / 45.0
            else:
                d_ch = torch.stack((d_shared[i], d_local[i], d_log[i]))
            out.append(torch.cat((packed[i][0], d_ch, packed[i][1]), dim=0))
        return {
            "maps": torch.stack(out).clamp(0.0, 1.0).to(torch.float16).contiguous(),
            "extrinsics": extrinsics.contiguous(),
            "intrinsics": torch.stack(intrinsics).contiguous(),
            "scene_stats": stats.contiguous(),
        }


def add_cogt_arguments(ap) -> None:
    ap.add_argument("--cogt-maps", type=Path, default=None, help="Cache directory of four-step DiT geometry maps")
    ap.add_argument(
        "--generation-python",
        default=os.environ.get("SPATIALWM_GENERATION_PYTHON"),
        help="Python interpreter of the generation environment; generates missing CoGT maps automatically",
    )


def prepare_missing_maps(
    images: Iterable[Image.Image],
    cache_dir: Path,
    paths: ReleasePaths,
    generation_python: str | None,
) -> None:
    """Generate missing maps in a separate generation-environment process before loading the VLM."""
    seen: set[str] = set()
    if not generation_python:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cogt-input-", dir=cache_dir) as tmp:
        tmp_path = Path(tmp)
        files = []
        for image in images:
            key = image_key(image)
            if key in seen:
                continue
            seen.add(key)
            if not (cache_dir / f"{key}.pt").is_file():
                p = tmp_path / f"{key}.png"
                image.convert("RGB").save(p, compress_level=1)
                files.append(str(p))
        if not files:
            return
        manifest = tmp_path / "images.json"
        manifest.write_text(json.dumps(files))
        env = dict(os.environ)
        for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                     "GROUP_RANK", "TORCHELASTIC_RUN_ID", "PYTHONPATH"):
            env.pop(name, None)
        cmd = [
            generation_python, str(REPO_ROOT / "scripts" / "prepare_cogt_maps.py"),
            "--release-root", str(paths.release_root),
            "--cache-dir", str(cache_dir),
            "--images-json", str(manifest),
        ]
        if torch.cuda.is_available():
            current = torch.cuda.current_device()
            visible = env.get("CUDA_VISIBLE_DEVICES")
            if visible:
                devices = [x.strip() for x in visible.split(",")]
                env["CUDA_VISIBLE_DEVICES"] = devices[current]
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(current)
        subprocess.run(cmd, check=True, env=env)
