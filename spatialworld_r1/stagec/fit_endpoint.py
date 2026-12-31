"""Temporal correspondences and video depth measurements."""
import torch


def warp_pairs(frames):
    from .video_physical import visible_matches
    result=[]
    for i,(a,b) in enumerate(zip(frames,frames[1:])):
        if a.get('camera_c2w') is not None and b.get('camera_c2w') is not None:
            y,x,v,u=visible_matches(a,b)
            if len(y):
                result.append((i,y,x,v,u))
    return result


def measure(gray,gt,mask,z,warp,fit):
    from . import positive_affine_depth_v2 as G
    err=gray-gt
    metrics={'gray_mae':float(err[mask].abs().mean())}
    pairs=mask[:-1] & mask[1:]
    if pairs.any():
        metrics['temporal_gray_mae']=float(err.diff(dim=0)[pairs].abs().mean())
    if warp:
        residuals=[(err[i,y,x]-err[i+1,v,u]).abs() for i,y,x,v,u in warp]
        metrics['warp_gray_mae']=float(torch.cat(residuals).mean())
    if fit:
        x=(((gray-.5)/.4+1)/2).clamp(0,1)[mask].double()
        depth=z[mask].double()
        params=G.fit_positive_affine_depth(x,depth)
        if params is None:
            metrics.update(absrel=1.,delta1=0.)
        else:
            scale,bias=params
            aligned=(scale*x+bias).reciprocal()
            metrics.update(absrel=float(((aligned-depth).abs()/depth).mean()),
                           delta1=float((torch.maximum(aligned/depth,depth/aligned)<1.25).double().mean()))
    return metrics
