"""Shared cropping and vFoV conventions for camera evaluation and map preparation."""

from pathlib import Path

from PIL import Image


def add_camera_protocol_argument(parser) -> None:
    parser.add_argument(
        "--camera-protocol", choices=("square", "augmented"), default="square",
        help="Camera inputs: a single 512x512 center crop (default), or the multi-view "
             "ensemble with square and aspect-matched crops plus mirrored Direct predictions.",
    )


def camera_views(path: Path, protocol: str) -> list[tuple[Image.Image, float]]:
    """Return unflipped inputs and the factors mapping their vFoVs to the full image."""
    from spatialwm_state.understanding.benchmarks import SQUARE
    from spatialwm_state.understanding.puffin import to_bucket

    if protocol not in ("square", "augmented"):
        raise ValueError(f"Unknown camera protocol: {protocol}")
    with Image.open(path) as src:
        rgb = src.convert("RGB")
    views = []
    for bucket in ((SQUARE,) if protocol == "square" else (SQUARE, None)):
        image, retained_height = to_bucket(rgb, bucket)
        views.append((image, 1.0 / retained_height))
    return views


def iter_camera_images(directory: Path, rows: list[dict], protocol: str):
    for row in rows:
        for image, _ in camera_views(directory / row["fname"], protocol):
            yield image
