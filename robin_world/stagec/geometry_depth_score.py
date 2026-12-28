"""Physical depth metrics on a single shared affine gauge for all frames of a clip."""
import numpy as np
import torch
from .positive_affine_depth_v2 import solve


def score_depth(gray,z,mask):
    from . import positive_affine_depth_v2 as G
    x=(((gray-.5)/.4+1)/2).clamp(0,1)[mask].double().cpu()
    z=z[mask].double().cpu()
    pair,detail=solve(x,z,legacy_fit=G.fit_positive_affine_depth)
    if pair is None:raise ValueError('Insufficient valid pixels for clip depth')
    s,b=pair
    pred=(s*x+b).reciprocal();delta1=(torch.maximum(pred/z,z/pred)<1.25).double().mean().item()
    rng=np.random.default_rng(547219);a,c=rng.integers(0,len(x),size=(2,65536));inverse=z.numpy()**-1
    gap=inverse[a]-inverse[c];spread=np.diff(np.quantile(inverse,[.25,.75])).item();keep=np.abs(gap)>max(1e-9,.05*spread)
    metrics=dict(absrel=detail['full_absrel'],delta1=delta1)
    if keep.sum()>=100:
        xx=x.numpy();hit=np.sign(gap[keep])*np.sign(xx[a[keep]]-xx[c[keep]])
        metrics['depth_order_accuracy']=float(((hit>0).sum()+.5*(hit==0).sum())/len(hit))
    return metrics
