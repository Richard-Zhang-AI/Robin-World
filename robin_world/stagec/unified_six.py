"""Metrics for paired video geometry predictions."""
import torch

from .fit_endpoint import measure, warp_pairs
from .video_physical import clip_metrics

MAPS = ('camera', 'depth', 'normal')


def video_metrics(pred, frames, warp):
    import torch
    from .fit_endpoint import measure
    from .video_physical import clip_metrics
    gray = pred['depth'].mean(1)
    gt = torch.stack([f['images']['depth'].mean(0) for f in frames])
    z = torch.stack([f['z'] for f in frames])
    mask = torch.stack([f['masks']['depth'] for f in frames]) & z.isfinite() & (z>0)
    if not mask.any() or not (mask[:-1] & mask[1:]).any():
        raise ValueError('Cannot evaluate depth/continuity on this preselected track')
    if not all(x.isfinite().all() for x in pred.values()):
        raise FloatingPointError('Nonfinite validation prediction')
    from .geometry_depth_score import score_depth as score
    metrics = measure(gray,gt,mask,z,warp,True)
    metrics.update(legacy_absrel=metrics['absrel'],legacy_delta1=metrics['delta1'])
    metrics.update(score(gray,z,mask))
    per = [{n:v[i] for n,v in pred.items() if n!='depth'} for i in range(len(frames))]
    physical = clip_metrics(per,frames)
    metrics.update({k:v for k,v in physical.items() if k != 'pixel_counts'})
    return metrics


def metrics(pred,frames):
    warp=warp_pairs(frames)
    results=video_metrics(pred,frames,warp)
    physical=clip_metrics([{m:pred[m][i] for m in MAPS} for i in range(8)],frames)
    for k,v in physical.items():
        if k!='pixel_counts':results[k]=v
    for k in MAPS:
        vals=[(pred[k][i]-f['images'][k]).abs()[:,f['masks'][k]] for i,f in enumerate(frames) if k in f['images'] and f['masks'][k].any()]
        if vals:results[k+'_map_mae']=float(torch.cat(vals,dim=1).mean())
    return results
