"""Stage-C 20-step flow-matching inference."""
import hashlib
import json

SEED = 42
STEPS = 20
SHIFT = 3.


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def to_video(rgb):
    import torch
    return torch.stack([x.float().div(255.) for x in rgb], dim=1)[None].cuda()


def unified_prediction(model, rgb, h, tags, names):
    z = model.encode_frames(rgb, seed=SEED)
    if h.ndim == 2:
        h = h[None]
    out = model.sample(h.cuda(), tags.cuda(), z, model.map_ids(names), steps=STEPS, shift=SHIFT, seed=SEED)
    result = {}
    for i, name in enumerate(names):
        value = model.decode_frames(out[:,i], rgb.shape[2])
        if tuple(value.shape) != tuple(rgb.shape) or not value.isfinite().all():
            raise ValueError('Invalid decoded shape or values for '+name)
        result[name] = value[0].permute(1,0,2,3).float().cpu()
    return result
