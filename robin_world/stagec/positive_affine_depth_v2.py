"""Positive affine disparity alignment on one already-masked image or entire clip."""
import math

import numpy as np
import torch


def fit_positive_affine_depth(a:torch.Tensor,z:torch.Tensor,max_search_pts:int=16384):
 """Find positive affine inverse-depth alignment (scale > 0, scale*a + shift > 0) minimizing AbsRel."""
 a=a.double().reshape(-1);z=z.double().reshape(-1)
 if a.numel()<2:return None
 b=z.reciprocal();aa=a-a.mean();bb=b-b.mean();var=aa.square().mean();cov=(aa*bb).mean()
 if not torch.isfinite(var) or not torch.isfinite(cov) or var<1e-10 or cov<=0:return None
 a_min=float(a.min());u=a-a_min;span=float(u.max())
 if not math.isfinite(span) or span<1e-8:return None
 stride=max(1,u.numel()//max_search_pts);us=u[::stride];zs=z[::stride]
 def eval_alpha(alpha_val:float,u_vec:torch.Tensor,z_vec:torch.Tensor):
  denom=z_vec*(alpha_val*u_vec+1.);r=denom.reciprocal();order=torch.argsort(denom)
  cum_w=torch.cumsum(r[order],0);idx=int(torch.searchsorted(cum_w,.5*cum_w[-1]).clamp(0,denom.numel()-1))
  beta=float(denom[order[idx]]);loss=float((beta*r-1.).abs().mean());return loss,beta
 lo_x,hi_x=-8.,14.;xs=torch.linspace(lo_x,hi_x,65,dtype=torch.float64);best_x=0.;best_loss=float('inf')
 for x in xs:
  loss,_=eval_alpha(math.exp(float(x))/span,us,zs)
  if loss<best_loss:best_loss=loss;best_x=float(x)
 dx=(hi_x-lo_x)/64.;lo,hi=best_x-dx,best_x+dx;gr=(5.**.5-1.)/2.
 c=hi-gr*(hi-lo);d=lo+gr*(hi-lo);fc=eval_alpha(math.exp(c)/span,us,zs)[0];fd=eval_alpha(math.exp(d)/span,us,zs)[0]
 for _ in range(18):
  if fc<fd:hi=d;d=c;fd=fc;c=hi-gr*(hi-lo);fc=eval_alpha(math.exp(c)/span,us,zs)[0]
  else:lo=c;c=d;fc=fd;d=lo+gr*(hi-lo);fd=eval_alpha(math.exp(d)/span,us,zs)[0]
 alpha_opt=math.exp(.5*(lo+hi))/span;_,beta_opt=eval_alpha(alpha_opt,u,z)
 if not math.isfinite(beta_opt) or beta_opt<=0:return None
 eps=1./beta_opt;scale=alpha_opt*eps;shift=eps-scale*a_min
 return scale,shift


VERSION = 'positive-affine-depth-full-valid-v2.0'


def _weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order], dtype=np.float64)
    index = int(np.searchsorted(cumulative, .5 * cumulative[-1]))
    return float(values[order[index]])


def solve(a, z, *, legacy_fit, max_search_pts=16384, reference_pairs=None):
    """Return (parameters, diagnostics); every final comparison uses the same full set.

    For u=(a-min(a))/span, write predicted depth as beta/(1+k*u).
    At fixed k>=0, minimizing mean |beta/(z*(1+k*u))-1| has an exact
    weighted-median solution. k is searched on the complete valid population.
    All returned slopes are strictly positive, including the finite near-constant
    fallback. Optional positive (s,b) references are also genuine incumbents.
    """
    x_tensor = torch.as_tensor(a).detach().to(dtype=torch.float64, device='cpu').reshape(-1)
    depth_tensor = torch.as_tensor(z).detach().to(dtype=torch.float64, device='cpu').reshape(-1)
    if x_tensor.shape != depth_tensor.shape:
        raise ValueError('Prediction and ground truth need the same valid pixels')
    report = {'version': VERSION, 'valid_pixels': x_tensor.numel()}
    if x_tensor.numel() < 2:
        return None, report
    x, depth = x_tensor.numpy(), depth_tensor.numpy()
    if not np.isfinite(x).all() or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError('Mask nonfinite inputs and nonpositive camera-Z before alignment')
    if max_search_pts < 1:
        raise ValueError('max_search_pts must be positive')
    xmin, xmax = float(x.min()), float(x.max())
    span = xmax - xmin
    scores = {}
    best_pair, best_loss, winner = None, math.inf, None
    def consider(name, scale, bias, *, note=False):
        nonlocal best_pair, best_loss, winner
        loss = math.inf
        if np.isfinite([scale,bias]).all() and scale > 0:
            # Evaluate returned coefficients in exactly the ordinary caller's parameterization.
            inverse = scale*x + bias
            if np.isfinite(inverse).all() and np.all(inverse > 0):
                loss = float(np.abs(((1. / inverse) - depth) / depth).mean())
        if note:
            scores[name] = {'scale': float(scale), 'bias': float(bias), 'loss': loss if math.isfinite(loss) else None}
        if loss < best_loss:
            best_pair, best_loss, winner = (float(scale),float(bias)), loss, name
        return loss

    const_depth = _weighted_median(depth, 1. / depth)
    eps_slope = 1.e-12 / max(1.,abs(xmin),abs(xmax)) / const_depth
    consider('near_constant',eps_slope,1. / const_depth-eps_slope*xmin,note=True)
    legacy = legacy_fit(x_tensor,depth_tensor,max_search_pts=max_search_pts)
    if legacy is not None:
        consider('legacy',*legacy,note=True)
    for label,pair in (reference_pairs or {}).items():
        consider('provided/'+label,*pair,note=True)
    if span > 0 and math.isfinite(span):
        unit = (x-xmin)/span
        cache = {}
        def profile(log_k):
            if log_k not in cache:
                k=math.exp(log_k)
                denom=depth*(1.+k*unit)
                if not np.isfinite(denom).all():return math.inf
                beta=_weighted_median(denom,1./denom)
                scale=(k/span)/beta
                loss=consider('full_profile',scale,1./beta-scale*xmin)
                cache[log_k]=(loss,scale,1./beta-scale*xmin)
            return cache[log_k][0]

        # The previous fit can be anywhere in this interval. Its original s,b
        # remain independently eligible even if this grid misses its basin.
        grid=set([-28.,-20.,-16.,*np.arange(-12.,16.01,.5),20.,24.,28.,32.])
        if legacy is not None:
            floor=legacy[0]*xmin+legacy[1]
            if floor>0 and legacy[0]>0:
                k=legacy[0]*span/floor
                if math.isfinite(k) and k>0:grid.add(max(-40.,min(40.,math.log(k))))
        grid=sorted(grid)
        losses=[profile(x0) for x0 in grid]
        # Retain all three-point minima, including those caused by saturation or long tails.
        # Flat duplicate plateaus need no repeated refinement.
        gold=(math.sqrt(5.)-1.)/2.
        for i in range(1,len(grid)-1):
            mid=losses[i]
            if not (mid<=losses[i-1] and mid<=losses[i+1] and
                    (mid<losses[i-1] or mid<losses[i+1])):continue
            left,right=grid[i-1],grid[i+1]
            v1,v2=right-gold*(right-left),left+gold*(right-left)
            for _ in range(24):
                if profile(v1)<profile(v2):
                    right,v2=v2,v1;v1=right-gold*(right-left)
                else:
                    left,v1=v1,v2;v2=left+gold*(right-left)
            profile(.5*(left+right))
        one=cache[0.]
        scores['fixed_shape_k1']={'scale':one[1],'bias':one[2],'loss':one[0]}
        report['full_profile_evaluations']=len(cache)
    if best_pair is None:
        raise FloatingPointError('No numerically representable positive affine depth transform')
    report.update(winner=winner,full_absrel=best_loss,incumbents=scores,span=span,minimum_prediction=xmin)
    return best_pair,report
