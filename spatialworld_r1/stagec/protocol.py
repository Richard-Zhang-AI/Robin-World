"""Metric geometry preparation with the bundled depth and normal encoders."""
import torch
import torch.nn.functional as F

from spatialworld_r1_state.understanding.teacher import depth_image, normal_image
from spatialworld_r1_state.understanding.maps import camera_map


PROTOCOL = "imago_geometry_per_frame_v1"


def camera_rays(intrinsics, height, width):
    """OpenCV rays with z=1, pixel centers u+.5/v+.5, and pixel-space K."""
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise ValueError("Expected pixel-space K of shape [B,3,3]")
    if not torch.isfinite(intrinsics).all():
        raise ValueError("Nonfinite camera intrinsics")
    if not torch.allclose(intrinsics[:, 2], intrinsics.new_tensor([0, 0, 1]).expand(len(intrinsics), -1)):
        raise ValueError("Expected a calibrated pinhole image")
    if (intrinsics[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Expected positive focal lengths")
    y, x = torch.meshgrid(torch.arange(height, device=intrinsics.device, dtype=intrinsics.dtype) + 0.5,
                          torch.arange(width, device=intrinsics.device, dtype=intrinsics.dtype) + 0.5,
                          indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), -1)
    rays = torch.einsum("bij,hwj->bhwi", torch.linalg.inv(intrinsics), pixels)
    return rays / rays[..., 2:3]


def resample_intrinsics(intrinsics, *, scale_x, scale_y, offset_x=0.0, offset_y=0.0):
    """Apply the same pixel affine transform used by RGB, depth, and validity."""
    affine = intrinsics.new_tensor([[scale_x, 0, offset_x], [0, scale_y, offset_y], [0, 0, 1]])
    if min(scale_x, scale_y) <= 0:
        raise ValueError("Nonpositive image scale")
    return affine @ intrinsics


def local_plane_normals(z, validity, intrinsics, *, relative_jump=0.05):
    """Confidence-filtered inverse-depth plane fit with two-degree support.

    1/Z is affine in pixel coordinates for a 3D plane. Weighted local fits
    ignore missing measurements and suppress sensor noise without filling
    holes with invented normal labels. K transforms the fitted covector into
    the exact same OpenGL normal convention as the historical encoder.
    """
    results, masks = [], []
    for j in range(len(z)):
        zz = z[j:j + 1].float()
        valid = validity[j:j + 1] & torch.isfinite(zz) & (zz > 0)
        radius = max(2, min(24, round(float(intrinsics[j, 1, 1]) * 0.01745506493)))
        kernel = radius * 2 + 1
        offsets = torch.arange(-radius, radius + 1, device=z.device, dtype=torch.float32)
        basis = torch.stack((torch.ones_like(offsets), offsets, offsets.square()))
        inv = torch.where(valid, zz.clamp_min(1e-8).reciprocal(), 0)
        values = torch.stack((valid.float(), inv, inv.square()), dim=1)
        horizontal = F.conv2d(values, basis[:, None, None, :].repeat(3, 1, 1, 1), padding=(0, radius), groups=3)
        moments = F.conv2d(horizontal, basis[:, None, :, None].repeat(9, 1, 1, 1), padding=(radius, 0), groups=9)
        m = moments.reshape(1, 3, 3, 3, *zz.shape[-2:])
        n, sx, sy = m[:, 0, 0, 0], m[:, 0, 1, 0], m[:, 0, 0, 1]
        sxx, sxy, syy = m[:, 0, 2, 0], m[:, 0, 1, 1], m[:, 0, 0, 2]
        sf, sxf, syf, sf2 = m[:, 1, 0, 0], m[:, 1, 1, 0], m[:, 1, 0, 1], m[:, 2, 0, 0]
        nn = n.clamp_min(1)
        xx, xy, yy = sxx - sx.square()/nn, sxy - sx*sy/nn, syy - sy.square()/nn
        xf, yf = sxf - sx*sf/nn, syf - sy*sf/nn
        det = xx*yy - xy.square()
        a = (xf*yy - yf*xy)/det.clamp_min(1e-8)
        b = (yf*xx - xf*xy)/det.clamp_min(1e-8)
        c = (sf - a*sx - b*sy)/nn
        v, u = torch.meshgrid(torch.arange(zz.shape[-2], device=z.device) + .5,
                              torch.arange(zz.shape[-1], device=z.device) + .5, indexing='ij')
        coeff = torch.stack((a, b, c-a*u-b*v), -1)
        normal = torch.einsum('ij,bhwj->bhwi', intrinsics[j].float().T, coeff)
        normal = F.normalize(-normal, dim=-1) * normal.new_tensor([1, -1, -1])
        residual = ((sf2-a*sxf-b*syf-c*sf).clamp_min(0)/nn).sqrt()/c.abs().clamp_min(1e-6)
        # Conservative small-noise slope uncertainty in calibrated ray space.
        # A low depth residual alone does not bound normal-angle noise at long f.
        uncertainty = residual * ((intrinsics[j, 0, 0].square()*yy + intrinsics[j, 1, 1].square()*xx).clamp_min(0)/det.clamp_min(1e-8)).sqrt()
        high = F.max_pool2d(torch.where(valid, zz, -torch.inf)[:, None], kernel, 1, radius)[:, 0]
        low = -F.max_pool2d(-torch.where(valid, zz, torch.inf)[:, None], kernel, 1, radius)[:, 0]
        keep = valid & (n >= .65*kernel*kernel) & (det > 1e-6) & (c > 0) & (residual < .02)
        keep &= uncertainty < 0.08748866353  # tan(5 degrees)
        keep &= (high-low <= relative_jump/c.clamp_min(1e-8)) & torch.isfinite(normal).all(-1)
        keep[:, :radius] = False; keep[:, -radius:] = False
        keep[:, :, :radius] = False; keep[:, :, -radius:] = False
        results.append(normal); masks.append(keep)
    return torch.cat(results), torch.cat(masks)


def encode_targets(z, validity, intrinsics, *, camera_deg=None, normal_relative_jump=None, normal_method="central"):
    """Per-frame historical depth encoding plus normals from actual calibrated rays.

    Input must already be RGB-registered, undistorted camera-Z meters. Distorted
    source images require a source-camera unprojection or a joint RGB/depth remap
    before this function. Real-world gravity is supplied separately from verified
    pose metadata and is never inferred from an arbitrary reconstruction frame.
    """
    if z.ndim != 3 or validity.shape != z.shape or validity.dtype != torch.bool:
        raise ValueError("Expected camera-Z and a matching boolean validity mask")
    rays = camera_rays(intrinsics.float(), *z.shape[-2:])
    valid = validity & torch.isfinite(z) & (z > 0)
    safe = torch.where(valid, z.float(), torch.ones_like(z, dtype=torch.float32))
    smoothed = F.avg_pool2d(F.pad(safe[:, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[:, 0]
    points = rays * smoothed[..., None]
    du = F.pad((points[:, :, 2:] - points[:, :, :-2]).permute(0, 3, 1, 2), (1, 1, 0, 0), mode="replicate").permute(0, 2, 3, 1)
    dv = F.pad((points[:, 2:] - points[:, :-2]).permute(0, 3, 1, 2), (0, 0, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    normals = -torch.cross(du, dv, dim=-1)
    norm = torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
    normals = normals / norm.clamp_min(1e-8)
    normals = normals * normals.new_tensor([1, -1, -1])
    # Erosion excludes every invalid point influencing the 3x3 smooth + derivative.
    normal_valid = -F.max_pool2d(-valid[:, None].float(), 5, stride=1, padding=2)[:, 0] > 0.5
    normal_valid &= torch.isfinite(normals).all(-1) & (norm[..., 0] > 1e-8)
    if normal_relative_jump is not None:
        if not 0 < normal_relative_jump < 1:
            raise ValueError("Normal discontinuity threshold must be in (0,1)")
        high = F.max_pool2d(safe[:, None], 5, stride=1, padding=2)[:, 0]
        low = -F.max_pool2d(-safe[:, None], 5, stride=1, padding=2)[:, 0]
        normal_valid &= high - low <= normal_relative_jump * z.clamp_min(0.1)
    # Padded border values cannot define a two-sided surface derivative.
    normal_valid[:, :2] = False
    normal_valid[:, -2:] = False
    normal_valid[:, :, :2] = False
    normal_valid[:, :, -2:] = False
    if normal_method == "inverse_plane":
        normals, normal_valid = local_plane_normals(z, valid, intrinsics, relative_jump=normal_relative_jump or .05)
    elif normal_method != "central":
        raise ValueError("Unknown normal estimator")
    result = {"depth": depth_image(safe, valid), "normal": normal_image(normals, normal_valid),
              "depth_valid": valid, "normal_valid": normal_valid, "normals": normals}
    if camera_deg is not None:
        if (camera_deg.shape != (len(z), 3) or not torch.isfinite(camera_deg).all()
                or (camera_deg[:, 2] <= 0).any() or (camera_deg[:, 2] >= 180).any()):
            raise ValueError("Expected verified camera roll/pitch/vFoV in degrees")
        result["camera"] = camera_map(camera_deg, *z.shape[-2:])
    return result
