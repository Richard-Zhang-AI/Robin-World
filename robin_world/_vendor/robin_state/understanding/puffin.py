"""Puffin data: the Puffin-4M and Puffin-Cam-15M training streams (ModelScope mirrors) and the camera benchmarks.

Puffin-4M ships 10k-image ``local_folder/NNNNNN.tar.gz`` shards with matching ``cap_folder`` (scene caption +
camera) and ``cap_folder_cot`` (``<think>`` spatial reasoning + ``<answer>``) archives; camera values are in
radians and become degrees here.  Puffin-Cam-15M (Puffin-World's training set) pairs ``image_folder/NNNNNN.zip``
with ``cap_folder/NNNNNN.zip`` at native aspect ratios and has no reasoning captions.  Shards are read sequentially
and shuffled through a buffer; each epoch re-lists the shards, so archives that finish downloading join the stream.
A stream is a pure function of its seed, so a restart continues it by skipping the batches it already served
(images are decoded on yield).
"""

from __future__ import annotations

import csv
import io
import json
import math
import random
import re
import tarfile
import time
import zipfile
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from torch.utils.data import IterableDataset, get_worker_info

DEFAULT_TASKS = {"cot": 0.6, "direct": 0.25, "caption": 0.15}
CAM15M_TASKS = {"direct": 0.6, "caption": 0.4}
# Cam-15M training sizes: about 512 x 512 pixels with sides a multiple of 32 (VAE stride x patch, and the vision
# tower's 16-pixel patches merged 2 x 2), aspect ratios 1:2.1 .. 2.1:1.
_LANDSCAPE = ((512, 512), (544, 480), (576, 448), (608, 416), (672, 384), (736, 352))
BUCKETS = tuple(sorted(set(_LANDSCAPE) | {(h, w) for w, h in _LANDSCAPE}))
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
_CAMERA_SENTENCE = re.compile(r"\s*The camera parameters[^:]*:\s*([-\d.,\s]+)\.?\s*$", re.IGNORECASE | re.DOTALL)
_ANSWER = re.compile(r"<answer>\s*([-\d.,\s]+)</answer>", re.IGNORECASE)
_THINK = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


def _degrees(values: Sequence[float]) -> tuple[float, float, float]:
    roll, pitch, vfov = (math.degrees(float(v)) for v in values[:3])
    return roll, pitch, vfov


def _numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", text)]


def split_caption(caption: str) -> tuple[str, tuple[float, float, float] | None]:
    """Scene description and camera (degrees) of a Puffin caption ``"<scene> The camera parameters (…) are: r, p, f."``."""

    match = _CAMERA_SENTENCE.search(caption)
    if not match:
        return caption.strip(), None
    numbers = _numbers(match.group(1))
    return caption[: match.start()].strip(), _degrees(numbers) if len(numbers) >= 3 else None


def split_cot(text: str) -> tuple[str, tuple[float, float, float] | None]:
    think = _THINK.search(text)
    answer = _ANSWER.search(text)
    numbers = _numbers(answer.group(1)) if answer else []
    return (think.group(1).strip() if think else ""), (_degrees(numbers) if len(numbers) >= 3 else None)


def _json_members(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".json"):
                handle = archive.extractfile(member)
                if handle is not None:
                    out[member.name[: -len(".json")]] = json.loads(handle.read())
    return out


def available_shards(root: Path) -> list[int]:
    shards = []
    for path in sorted((root / "training_data" / "local_folder").glob("*.tar.gz")):
        name = path.name[: -len(".tar.gz")]
        if name.isdigit() and (root / "training_data" / "cap_folder_cot" / path.name).is_file():
            shards.append(int(name))
    return shards


def cam15m_shards(root: Path) -> list[int]:
    shards = []
    for path in sorted((root / "image_folder").glob("*.zip")):
        if path.stem.isdigit() and (root / "cap_folder" / path.name).is_file():
            shards.append(int(path.stem))
    return shards


def bucket_of(width: int, height: int) -> tuple[int, int]:
    """The training size whose aspect ratio is nearest (in log) to ``width / height``."""

    aspect = math.log(width / height)
    return min(BUCKETS, key=lambda b: abs(math.log(b[0] / b[1]) - aspect))


def to_bucket(image: Any, bucket: tuple[int, int] | None = None) -> tuple[Any, float]:
    """An image centre-cropped to a bucket's aspect ratio (default: its nearest) and resized to it, and the share
    of its rows the crop kept.  A centred crop keeps roll and pitch; cropping rows narrows the vertical FoV."""

    from PIL import Image

    width, height = image.size
    bw, bh = bucket or bucket_of(width, height)
    if width * bh > height * bw:
        crop_w, crop_h = round(height * bw / bh), height
    else:
        crop_w, crop_h = width, round(width * bh / bw)
    left, top = (width - crop_w) // 2, (height - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h)).resize((bw, bh), Image.BICUBIC), crop_h / height


def crop_vfov(vfov: float, rows: float) -> float:
    """Vertical FoV (degrees) of the centred crop keeping a share ``rows`` of an image's rows."""

    return math.degrees(2 * math.atan(math.tan(math.radians(vfov) / 2) * rows))


def zoom_crop(image: Any, camera: tuple[float, float, float], share: float, resize: bool = True) -> tuple[Any, tuple[float, float, float]]:
    """Centred crop keeping ``share`` of the rows and columns (resized back to the input size by default): roll and
    pitch stay, the vertical FoV narrows to :func:`crop_vfov` of the kept rows."""

    from PIL import Image

    width, height = image.size
    crop_w, crop_h = max(32, round(width * share)), max(32, round(height * share))
    left, top = (width - crop_w) // 2, (height - crop_h) // 2
    image = image.crop((left, top, left + crop_w, top + crop_h))
    if resize:
        image = image.resize((width, height), Image.BICUBIC)
    roll, pitch, vfov = camera
    return image, (roll, pitch, crop_vfov(vfov, crop_h / height))


def fit_bucket(
    encoded: bytes, camera: tuple[float, float, float], bucket: tuple[int, int], zoom: float = 1.0
) -> tuple[Any, tuple[float, float, float]]:
    """Decode an image into a bucket (:func:`to_bucket`), with its camera, after an optional centred ``zoom`` crop.
    JPEGs decode at the smallest power-of-two reduction that still covers the bucket (of the zoomed region)."""

    from PIL import Image

    image = Image.open(io.BytesIO(encoded))
    width, height = image.size
    scale = max(bucket[0] / (width * zoom), bucket[1] / (height * zoom))
    image.draft("RGB", (math.ceil(width * scale), math.ceil(height * scale)))
    image = image.convert("RGB")
    if zoom < 1.0:
        image, camera = zoom_crop(image, camera, zoom, resize=False)
    image, rows = to_bucket(image, bucket)
    roll, pitch, vfov = camera
    return image, (roll, pitch, crop_vfov(vfov, rows) if rows != 1.0 else vfov)


class _ShardStream(IterableDataset):
    """Endless shuffled stream over the archives of a dataset, disjoint across ranks and dataloader workers.

    ``served_batches`` loader batches of ``batch_size`` were already drawn from this rank's stream (torch's loader
    takes them round-robin from its workers); each worker skips its share before yielding.  With ``data_world`` larger
    than ``world`` each process carries ``data_world / world`` ranks' streams (one block of workers each), so a run on
    fewer GPUs reads exactly the streams of the larger layout.
    """

    default_tasks: dict[str, float] = DEFAULT_TASKS

    def __init__(
        self,
        root: str | Path,
        *,
        seed: int = 0,
        rank: int = 0,
        world: int = 1,
        tasks: dict[str, float] | None = None,
        holdout: Sequence[int] = (),
        shuffle_buffer: int = 2000,
        min_shards: int = 1,
        served_batches: int = 0,
        batch_size: int = 1,
        data_world: int = 0,
        prior: dict[str, float] | None = None,
        zoom: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        # Near-level re-weighting {level_roll, level_pitch, keep_other} and narrow-FoV zoom crops {prob, lo, hi}.
        self.prior = dict(prior or {})
        self.zoom = dict(zoom or {})
        self.seed, self.rank, self.world = int(seed), int(rank), int(world)
        self.tasks = dict(tasks or self.default_tasks)
        self.holdout = set(int(s) for s in holdout)
        self.shuffle_buffer = int(shuffle_buffer)
        self.min_shards = int(min_shards)
        self.served_batches = int(served_batches)
        self.batch_size = int(batch_size)
        self.data_world = int(data_world) or self.world
        if self.data_world % self.world:
            raise ValueError(f"data_world {self.data_world} must be a multiple of world {self.world}")

    def _shards(self) -> list[int]:
        raise NotImplementedError

    def _keep(self, camera: tuple[float, float, float], rng: random.Random) -> bool:
        """Cameras within the near-level box are always kept, others with probability ``keep_other``: real photos are
        mostly near level, the panorama crops are spread over +-45 deg of roll and pitch."""

        keep_other = float(self.prior.get("keep_other", 1.0))
        if keep_other >= 1.0:
            return True
        roll, pitch, _ = camera
        if abs(roll) < self.prior["level_roll"] and abs(pitch) < self.prior["level_pitch"]:
            return True
        return rng.random() < keep_other

    def _zoom_share(self, key: str, task: str) -> float:
        """Share of rows and columns a centred zoom crop keeps (1.0: none); direct and caption answers only, since the
        reasoning texts name the field of view.  A pure function of the sample key and the stream seed."""

        if not self.zoom or task not in ("direct", "caption", "height"):
            return 1.0
        draw = random.Random(zlib.crc32(key.encode()) ^ (self.seed * 7919))
        if draw.random() >= float(self.zoom["prob"]):
            return 1.0
        return draw.uniform(float(self.zoom["lo"]), float(self.zoom["hi"]))

    def _shard(self, shard: int, rng: random.Random) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    def worker_stream(self) -> tuple[int, int, int]:
        """(slot, slots, batches this worker already served) of the calling dataloader worker."""

        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info is not None else (0, 1)
        share = self.data_world // self.world
        if workers % share:
            raise ValueError(f"{workers} dataloader workers cannot carry {share} ranks' streams evenly")
        per_rank = workers // share
        rank, local = self.rank + self.world * (worker // per_rank), worker % per_rank
        return rank * per_rank + local, self.data_world * per_rank, -(-max(0, self.served_batches - local) // per_rank)

    def _stream(self, slot: int, slots: int) -> Iterator[dict[str, Any]]:
        epoch = 0
        while True:
            shards = [s for s in self._shards() if s not in self.holdout]
            if len(shards) < max(self.min_shards, slots):
                time.sleep(60)
                continue
            rng = random.Random(self.seed * 1_000_003 + epoch * 7919 + slot)
            order = random.Random(self.seed * 1_000_003 + epoch).sample(shards, len(shards))
            buffer: list[dict[str, Any]] = []
            for shard in order[slot::slots]:
                for sample in self._shard(shard, rng):
                    if len(buffer) < self.shuffle_buffer:
                        buffer.append(sample)
                        continue
                    index = rng.randrange(len(buffer))
                    yield buffer[index]
                    buffer[index] = sample
            rng.shuffle(buffer)
            yield from buffer
            epoch += 1


class Puffin4M(_ShardStream):
    """Puffin-4M samples (512 x 512 renders) with direct, reasoning and caption answers."""

    def _shards(self) -> list[int]:
        return available_shards(self.root)

    def _shard(self, shard: int, rng: random.Random) -> Iterator[dict[str, Any]]:
        name = f"{shard:06d}.tar.gz"
        data = self.root / "training_data"
        cot = _json_members(data / "cap_folder_cot" / name)
        captions = _json_members(data / "cap_folder" / name) if (data / "cap_folder" / name).is_file() else {}
        names, weights = list(self.tasks), list(self.tasks.values())
        with tarfile.open(data / "local_folder" / name, "r|gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".jpg"):
                    continue
                key = member.name[: -len(".jpg")]
                handle = archive.extractfile(member)
                if handle is None or key not in cot:
                    continue
                think, camera = split_cot(str(cot[key].get("caption", "")))
                scene, caption_camera = split_caption(str(captions.get(key, {}).get("caption", "")))
                camera = camera or caption_camera
                if camera is None:
                    continue
                task = rng.choices(names, weights)[0]
                if (task == "cot" and not think) or (task == "caption" and not scene):
                    task = "direct"
                if not self._keep(camera, rng):
                    continue
                yield {"key": f"{shard:06d}/{key}", "jpeg": handle.read(), "camera": camera, "task": task, "think": think, "scene": scene, "height": ""}

    def batches(self, slot: int, slots: int, skip: int = 0) -> Iterator[list[dict[str, Any]]]:
        """Consecutive ``batch_size`` samples of a stream, the first ``skip`` batches passed over undecoded."""

        from PIL import Image

        stream = self._stream(slot, slots)
        while True:
            batch = [next(stream) for _ in range(self.batch_size)]
            if skip > 0:
                skip -= 1
                continue
            for sample in batch:
                image = Image.open(io.BytesIO(sample.pop("jpeg"))).convert("RGB")
                share = self._zoom_share(sample["key"], sample["task"])
                if share < 1.0:
                    image, sample["camera"] = zoom_crop(image, sample["camera"], share)
                sample["image"] = image
            yield batch

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in self.batches(*self.worker_stream()):
            yield from batch


class PuffinCam15M(_ShardStream):
    """Puffin-Cam-15M samples at their own aspect ratios, in whole batches of one training size.

    Every image goes to the bucket nearest its aspect ratio (:data:`BUCKETS`, see :func:`fit_bucket`) and a worker
    yields ``batch_size`` samples of one bucket at a time, so each loader batch is a single image group.  Bucketing
    reads JPEG headers only, so skipping served batches decodes nothing.  Tasks: direct and caption.
    """

    default_tasks = CAM15M_TASKS

    def _shards(self) -> list[int]:
        return cam15m_shards(self.root)

    def _shard(self, shard: int, rng: random.Random) -> Iterator[dict[str, Any]]:
        from PIL import Image

        name = f"{shard:06d}.zip"
        try:
            with zipfile.ZipFile(self.root / "cap_folder" / name) as archive:
                captions = {Path(n).stem: archive.read(n) for n in archive.namelist() if n.endswith(".json")}
            images = zipfile.ZipFile(self.root / "image_folder" / name)
        except (zipfile.BadZipFile, OSError) as exc:
            print(f"[cam15m] skipping shard {name}: {exc!r}", flush=True)
            return
        names, weights = list(self.tasks), list(self.tasks.values())
        with images:
            for member in images.namelist():
                key = Path(member).stem
                if not member.lower().endswith(_IMAGE_SUFFIXES) or key not in captions:
                    continue
                try:
                    doc = json.loads(captions[key])
                    scene, camera = split_caption(str(doc.get("caption", "")))
                    height = str(doc.get("camera_height") or "").strip()
                except ValueError as exc:
                    print(f"[cam15m] skipping {name}/{member}: {exc!r}", flush=True)
                    continue
                if camera is None:
                    continue
                task = rng.choices(names, weights)[0]
                if task == "caption" and not scene:
                    task = "direct"
                if task == "height":
                    # Balance the 87% Eye-level majority: keep all rare heights, subsample Eye-level to 12% (rest -> direct)
                    if not height or (height == "Eye-level shot" and rng.random() >= 0.12):
                        task = "direct"
                if not self._keep(camera, rng):
                    continue
                try:
                    encoded = images.read(member)
                    size = Image.open(io.BytesIO(encoded)).size if encoded else None
                except (ValueError, OSError, zipfile.BadZipFile, zlib.error) as exc:
                    print(f"[cam15m] skipping {name}/{member}: {exc!r}", flush=True)
                    continue
                if size is None or min(size) < 32:
                    continue
                yield {"key": f"cam15m/{shard:06d}/{key}", "jpeg": encoded, "size": size, "camera": camera, "task": task, "think": "", "scene": scene, "height": height}

    def batches(self, slot: int, slots: int, skip: int = 0) -> Iterator[list[dict[str, Any]]]:
        pending: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for sample in self._stream(slot, slots):
            bucket = bucket_of(*sample["size"])
            group = pending.setdefault(bucket, [])
            group.append(sample)
            if len(group) < self.batch_size:
                continue
            del pending[bucket]
            if skip > 0:
                skip -= 1
                continue
            decoded = []
            for item in group:
                try:
                    image, camera = fit_bucket(item.pop("jpeg"), item["camera"], bucket, zoom=self._zoom_share(item["key"], item["task"]))
                except (OSError, ValueError) as exc:
                    print(f"[cam15m] undecodable {item['key']}: {exc!r}", flush=True)
                    continue
                item.pop("size")
                decoded.append({**item, "image": image, "camera": camera})
            if decoded:
                # Undecodable images are replaced by others of the batch, keeping its size and the stream's batch count.
                yield [decoded[i % len(decoded)] for i in range(len(group))]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in self.batches(*self.worker_stream()):
            yield from batch


class CameraMix(IterableDataset):
    """Loader batches from Puffin-Cam-15M, a fraction ``puffin_fraction`` of them from Puffin-4M instead.

    Puffin-4M carries the reasoning answers Cam-15M lacks.  Batch ``j`` of a worker comes from Puffin-4M exactly when
    ``floor((j + 1) f) > floor(j f)``, so the first ``n`` batches hold ``floor(n f)`` of them and a restart skips
    each stream's share.  Both streams share the mix's layout and ``served_batches``; their own are ignored.
    """

    def __init__(self, cam15m: Any, puffin: Any, puffin_fraction: float, served_batches: int = 0) -> None:
        super().__init__()
        if cam15m.batch_size != puffin.batch_size or (cam15m.world, cam15m.data_world) != (puffin.world, puffin.data_world):
            raise ValueError("mixed streams need one batch size and data layout")
        self.cam15m, self.puffin = cam15m, puffin
        self.fraction = float(puffin_fraction)
        self.served_batches = int(served_batches)
        self.batch_size = cam15m.batch_size
        self.world = cam15m.world
        self.data_world = cam15m.data_world
        self.cam15m.served_batches = int(served_batches)

    def worker_stream(self) -> tuple[int, int, int]:
        self.cam15m.served_batches = self.served_batches
        return self.cam15m.worker_stream()

    def batches(self, slot: int, slots: int, skip: int = 0) -> Iterator[list[dict[str, Any]]]:
        from_puffin = math.floor(skip * self.fraction)
        cam15m = self.cam15m.batches(slot, slots, skip - from_puffin)
        puffin = self.puffin.batches(slot, slots, from_puffin)
        index = skip
        while True:
            source = puffin if math.floor((index + 1) * self.fraction) > math.floor(index * self.fraction) else cam15m
            yield next(source)
            index += 1

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for batch in self.batches(*self.worker_stream()):
            yield from batch


def puffin_und(root: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Puffin-Und benchmark (1000 rendered 512² views): ``images/*.jpg`` + ``cameras.csv`` (radians)."""

    from PIL import Image

    base = Path(root) / "benchmark" / "Puffin-Und"
    with open(base / "cameras.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows[: limit or len(rows)]:
        image = Image.open(base / "images" / row["fname"]).convert("RGB")
        out.append({"key": row["fname"], "image": image, "camera": _degrees([row["roll"], row["pitch"], row["vfov"]])})
    return out


def puffin_cam_bench(root: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Puffin-Cam-15M-Bench (600 held-out views, Puffin-16M release): zipped jpg + caption json."""

    from PIL import Image

    base = Path(root)
    with zipfile.ZipFile(base / "cap_folder" / "000000.zip") as zc:
        captions = {Path(n).stem: json.loads(zc.read(n)) for n in zc.namelist() if n.endswith(".json")}
    out = []
    with zipfile.ZipFile(base / "image_folder" / "000000.zip") as zi:
        for name in sorted(n for n in zi.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))):
            meta = captions.get(Path(name).stem)
            if meta is None:
                continue
            _, camera = split_caption(str(meta.get("caption", "")))
            if camera is None:
                continue
            out.append({"key": Path(name).stem, "image": Image.open(io.BytesIO(zi.read(name))).convert("RGB"), "camera": camera})
            if limit and len(out) >= limit:
                break
    return out



def puffin_cam_height_bench(root: str | Path, shard: int = 9, per_class: int = 32) -> list[dict[str, Any]]:
    """Class-balanced camera-height evaluation set (up to `per_class` per height class) from held-out shard `shard`."""

    from PIL import Image

    base = Path(root)
    name = f"{shard:06d}.zip"
    if not (base / "cap_folder" / name).is_file():
        shards = cam15m_shards(base)
        name = f"{shards[-1]:06d}.zip"
    with zipfile.ZipFile(base / "cap_folder" / name) as zc:
        captions = {Path(n).stem: json.loads(zc.read(n)) for n in zc.namelist() if n.endswith(".json")}
    counts: dict[str, int] = {}
    out: list[dict[str, Any]] = []
    with zipfile.ZipFile(base / "image_folder" / name) as zi:
        for member in sorted(n for n in zi.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))):
            stem = Path(member).stem
            meta = captions.get(stem)
            if meta is None:
                continue
            height = str(meta.get("camera_height") or "").strip()
            if not height or counts.get(height, 0) >= per_class:
                continue
            _, camera = split_caption(str(meta.get("caption", "")))
            if camera is None:
                continue
            image, cam_fit = fit_bucket(zi.read(member), camera, (512, 512))
            counts[height] = counts.get(height, 0) + 1
            out.append({"key": f"{Path(name).stem}/{stem}", "image": image, "camera": cam_fit, "height": height})
    return out
