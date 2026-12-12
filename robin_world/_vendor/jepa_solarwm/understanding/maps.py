"""Dense maps the generator draws for an image, and their decoding back to physical quantities.

``camera`` is the camera's Perspective Field — per pixel, the image-plane direction of world-up and the latitude
(elevation) of the pixel's ray — i.e. the gravity-anchored absolute part of Omni-Camera.  It is fully determined by
roll, pitch and vertical FoV, so those are recovered by fitting the field.  Camera frame: x right, y down, z forward.
Angles follow Puffin's labels: positive pitch looks up, positive roll turns the scene counter-clockwise in the image
(the horizon rises to the right).

Every map is a 3-channel image in [0, 1], so H3's VAE encodes it like any frame.  The VAE shifts the colours of such
smooth images by a few percent, which is degrees of camera error; :func:`read_camera` removes that error
self-consistently by passing the field of its current estimate through the same codec.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

MAP_TYPES = ("camera", "depth", "normal")
FIELD_RANGE = 0.4  # channel values span [0.5 - 0.4, 0.5 + 0.4], clear of the codec's saturation at 0 and 1


def camera_rays(vfov_deg: torch.Tensor, height: int, width: int, stride: int = 1) -> torch.Tensor:
    """(B, H/stride, W/stride, 3) unit rays through every ``stride``-th pixel centre of a centred pinhole camera."""

    focal = (height / 2.0) / torch.tan(torch.deg2rad(vfov_deg.float()) / 2.0)
    device = vfov_deg.device
    v, u = torch.meshgrid(
        torch.arange(0, height, stride, device=device, dtype=torch.float32) + 0.5 - height / 2.0,
        torch.arange(0, width, stride, device=device, dtype=torch.float32) + 0.5 - width / 2.0,
        indexing="ij",
    )
    focal = focal[:, None, None]
    rays = torch.stack((u / focal, v / focal, torch.ones_like(u / focal)), dim=-1)
    return rays / rays.norm(dim=-1, keepdim=True)


def world_up(roll_deg: torch.Tensor, pitch_deg: torch.Tensor) -> torch.Tensor:
    """(B, 3) world-up direction in the camera frame."""

    roll, pitch = -torch.deg2rad(roll_deg.float()), torch.deg2rad(pitch_deg.float())
    level = torch.stack((torch.zeros_like(pitch), -torch.cos(pitch), torch.sin(pitch)), dim=-1)
    cos, sin = torch.cos(roll), torch.sin(roll)
    return torch.stack((cos * level[:, 0] - sin * level[:, 1], sin * level[:, 0] + cos * level[:, 1], level[:, 2]), dim=-1)


def camera_field(
    roll: torch.Tensor, pitch: torch.Tensor, vfov: torch.Tensor, height: int, width: int, stride: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perspective Field: up-vectors (B, h, w, 2) in image coordinates and latitudes (B, h, w) in radians."""

    rays = camera_rays(vfov, height, width, stride)
    up = world_up(roll, pitch)[:, None, None, :]
    latitude = torch.asin((rays * up).sum(-1).clamp(-1.0, 1.0))
    planar = torch.stack(
        (up[..., 0] * rays[..., 2] - rays[..., 0] * up[..., 2], up[..., 1] * rays[..., 2] - rays[..., 1] * up[..., 2]), dim=-1
    )
    return planar / planar.norm(dim=-1, keepdim=True).clamp_min(1e-8), latitude


def field_image(up: torch.Tensor, latitude: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) image of up-vector x, y and latitude / (pi/2), each mapped from [-1, 1] to 0.5 +- FIELD_RANGE."""

    channels = torch.stack((up[..., 0], up[..., 1], latitude / (math.pi / 2.0)), dim=1)
    return 0.5 + FIELD_RANGE * channels.clamp(-1.0, 1.0)


def image_field(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`field_image`; the up-vectors are renormalised."""

    channels = (image.float() - 0.5) / FIELD_RANGE
    up = channels[:, :2].permute(0, 2, 3, 1)
    return up / up.norm(dim=-1, keepdim=True).clamp_min(1e-6), channels[:, 2] * (math.pi / 2.0)


def camera_map(camera_deg: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(B, 3, H, W) camera-field image of cameras given as (B, 3) roll / pitch / vertical FoV in degrees."""

    return field_image(*camera_field(camera_deg[:, 0], camera_deg[:, 1], camera_deg[:, 2], height, width))


def _field_error(params: torch.Tensor, up: torch.Tensor, latitude: torch.Tensor, height: int, width: int, stride: int) -> torch.Tensor:
    u_hat, lat_hat = camera_field(params[:, 0], params[:, 1], torch.exp(params[:, 2]), height, width, stride)
    return (1.0 - (u_hat * up).sum(-1)).mean((1, 2)) + ((lat_hat - latitude) ** 2).mean((1, 2))


def fit_camera(up: torch.Tensor, latitude: torch.Tensor, iterations: int = 200, stride: int = 8) -> torch.Tensor:
    """(B, 3) roll / pitch / vertical FoV in degrees that best explain a Perspective Field."""

    height, width = latitude.shape[1:]
    up, latitude = up[:, ::stride, ::stride].float(), latitude[:, ::stride, ::stride].float()
    centre_up = up[:, up.shape[1] // 2, up.shape[2] // 2]
    roll0 = torch.rad2deg(torch.atan2(-centre_up[:, 0], -centre_up[:, 1]))
    pitch0 = torch.rad2deg(latitude[:, latitude.shape[1] // 2, latitude.shape[2] // 2])
    with torch.no_grad():
        candidates = torch.log(torch.tensor([20.0, 35.0, 50.0, 65.0, 80.0, 100.0, 120.0, 140.0], device=up.device))
        errors = torch.stack(
            [
                _field_error(torch.stack((roll0, pitch0, value.expand_as(roll0)), -1), up, latitude, height, width, stride)
                for value in candidates
            ],
            dim=-1,
        )
        log_fov0 = candidates[errors.argmin(-1)]
    with torch.enable_grad():
        angles = torch.stack((roll0, pitch0), -1).detach().requires_grad_(True)
        log_fov = log_fov0.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([{"params": [angles], "lr": 0.5}, {"params": [log_fov], "lr": 0.01}])
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            _field_error(torch.cat((angles, log_fov[:, None]), -1), up, latitude, height, width, stride).sum().backward()
            optimizer.step()
    return torch.cat((angles, torch.exp(log_fov)[:, None]), -1).detach()


def read_camera(
    image: torch.Tensor, roundtrip: Callable[[torch.Tensor], torch.Tensor] | None = None, iterations: int = 2
) -> torch.Tensor:
    """(B, 3) camera of decoded camera-field images.

    With the codec's ``roundtrip`` (encode then decode), each iteration renders the field of the current estimate,
    passes it through the codec and subtracts the codec's deviation from the decoded image before refitting.
    """

    estimate = fit_camera(*image_field(image))
    if roundtrip is None:
        return estimate
    height, width = image.shape[-2:]
    for _ in range(iterations):
        rendered = camera_map(estimate, height, width)
        estimate = fit_camera(*image_field(image.float() - (roundtrip(rendered).float() - rendered)))
    return estimate
