"""Image-only CoGT sampling recipes shared by caching and direct inference."""

import torch


RECIPE_NAME = "joint4_camera_normal_depth1_camera45_v1"
MAP_NAMES = ("camera", "depth", "normal")
DEPTH_CAMERA = (0., 0., 45.)


import os as _os

def compose_maps(parent, depth):
    """Replace depth while preserving camera and normal values, dtype and bytes."""
    if parent.ndim != 4 or parent.shape[0] < 1 or parent.shape[1] != 9 or depth.shape != parent[:, 3:6].shape:
        raise ValueError("Invalid parent maps or replacement depth framing")
    if _os.environ.get("COGT_STRICT_AUDIT", "0") == "1":
        if not torch.isfinite(parent).all().item() or not torch.isfinite(depth).all().item():
            raise ValueError("Non-finite CoGT map")
    maps = parent.clone()
    maps[:, 3:6] = depth.to(dtype=maps.dtype, device=maps.device)
    if _os.environ.get("COGT_STRICT_AUDIT", "0") == "1":
        if maps.amin().item() < 0 or maps.amax().item() > 1:
            raise ValueError("CoGT RGB maps must be in [0,1]")
    return maps.contiguous()


@torch.no_grad()
def sample_depth1(dense, condition, tags, keyframe, *, shift=3., k0_context=None, decode=True):
    """Match the repaired dense branch's standalone one-step depth conditioner."""
    camera = torch.tensor([DEPTH_CAMERA], device=dense.device).expand(keyframe.shape[0], -1)
    latent = dense.sample(condition, tags, keyframe, dense.map_ids(("depth",)),
                          steps=1, shift=shift, seed=0, camera_deg=camera, k0_context=k0_context)
    return dense.decode(latent[:, 0]) if decode else latent


@torch.no_grad()
def sample_mixed_maps(dense, condition, tags, keyframe, *, shift=3., parent_maps=None):
    """Keep original joint4 camera/normal maps and use standalone depth1(camera45).

    Cached callers can supply the original float16 parent. Direct inference can
    omit it, generating the same joint4 map parent before the depth intervention.
    Parent dtype is retained, so the six preserved channels remain byte-identical.
    """
    reuse_k0 = _os.environ.get("COGT_REUSE_K0", "1") == "1"
    batch_dec = hasattr(dense, "decode_batch") and _os.environ.get("COGT_BATCH_DECODE", "1") == "1"
    if parent_maps is None:
        if reuse_k0 and batch_dec:
            joint, k0_ctx = dense.sample(
                condition, tags, keyframe, dense.map_ids(MAP_NAMES),
                steps=4, shift=shift, seed=0, return_k0_context=True,
            )
            depth1_lat = sample_depth1(dense, condition, tags, keyframe, shift=shift, k0_context=k0_ctx, decode=False)
            del k0_ctx
            mixed_lat = torch.stack((joint[:, 0], depth1_lat[:, 0], joint[:, 2]), dim=1)
            del joint, depth1_lat
            return dense.decode_batch(mixed_lat).contiguous()
        joint = dense.sample(condition, tags, keyframe, dense.map_ids(MAP_NAMES),
                             steps=4, shift=shift, seed=0)
        if batch_dec:
            parent_maps = dense.decode_batch(joint)
        else:
            parent_maps = torch.cat([dense.decode(joint[:, index]) for index in range(3)], dim=1)
        del joint
    return compose_maps(parent_maps, sample_depth1(dense, condition, tags, keyframe, shift=shift))
