"""Metrics on actual decoded geometry, with one disparity scale for the whole clip."""
import torch
from torch.nn import functional as F


def image3(tensor):
    x = tensor.detach().float().cpu()
    return x[0] if x.ndim == 4 else x


def angle(u, v):
    return torch.rad2deg(torch.acos((u * v).sum(0).clamp(-1, 1)))


def visible_matches(s, t, stride=4):
    """Return sensor pixels corresponding to the same visible static surface."""
    za, zb = s['z'].cpu().double(), t['z'].cpu().double()
    ha,wa = za.shape; hb,wb = zb.shape
    yy,xx = torch.meshgrid(torch.arange(0,ha,stride),torch.arange(0,wa,stride),indexing='ij')
    keep=s['masks']['depth'][yy,xx].bool() & (za[yy,xx]>0)
    yy,xx=yy[keep],xx[keep]
    if not xx.numel():
        return yy,xx,yy,xx
    pix=torch.stack([xx+.5,yy+.5,torch.ones_like(xx)]).double()
    xa=torch.linalg.solve(torch.as_tensor(s['K']).double(),pix)*za[yy,xx]
    b_from_a=torch.linalg.solve(torch.as_tensor(t['camera_c2w']).double(),torch.as_tensor(s['camera_c2w']).double())
    xb=b_from_a[:3,:3]@xa+b_from_a[:3,3:4]
    uvw=torch.as_tensor(t['K']).double()@xb
    u,v=torch.floor(uvw[:2]/uvw[2].clamp_min(1e-9)).long()
    keep=(xb[2]>0)&(u>=0)&(u<wb)&(v>=0)&(v<hb)
    u,v,xx,yy,zp=u[keep],v[keep],xx[keep],yy[keep],xb[2,keep]
    observed=zb[v,u]
    # Depth agreement rejects occlusions and moving surfaces that disagree in z.
    keep=t['masks']['depth'][v,u].bool() & (observed>0) & ((observed-zp).abs() <= .02+.02*zp)
    return yy[keep],xx[keep],v[keep],u[keep]


def clip_metrics(predictions, frames):
    """All distances below use decoded target images or native camera-Z in meters.

    clip_depth_mae uses the supervised common 0.1..0.9 inverse-depth gray target
    directly, without fitting a scale to predictions. Reprojection compares signed
    prediction errors at corresponding visible surfaces, accounting for GT motion.
    """
    if len(predictions) != len(frames) or not frames:
        raise ValueError('Expected corresponding predictions and target frames')
    errors, counts = {}, {}
    def accumulate(key, values):
        if not values.numel():
            return
        if not torch.isfinite(values).all():
            raise FloatingPointError('Nonfinite validation metric ' + key)
        errors[key] = errors.get(key, 0.) + values.double().sum().item()
        counts[key] = counts.get(key, 0) + values.numel()

    signed_depth = []
    for p, s in zip(predictions, frames):
        masks = s['masks']
        if 'depth' in p and 'depth' in s['images']:
            gray = image3(p['depth']).mean(0)
            signed = gray - image3(s['images']['depth']).mean(0)
            mask = masks['depth'].cpu().bool() & torch.isfinite(s['z']) & (s['z'] > 0)
            accumulate('clip_depth_gray_mae', signed[mask].abs())
            signed_depth.append(signed)
        else:
            signed_depth.append(None)
        if 'normal' in p and 'normal' in s['images']:
            target = F.normalize(image3(s['images']['normal'])-.5, dim=0)
            pred = F.normalize(image3(p['normal'])-.5, dim=0)
            accumulate('normal_deg', angle(pred,target)[masks['normal'].bool().cpu()])
        if 'camera' in p and 'camera' in s['images']:
            from spatialworld_r1_state.understanding.maps import image_field
            up, lat = image_field(image3(p['camera'])[None])
            gt_up, gt_lat = image_field(image3(s['images']['camera'])[None])
            valid = masks['camera'].bool().cpu()
            accumulate('up_deg',torch.rad2deg(torch.acos((up*gt_up).sum(-1).clamp(-1,1)))[0][valid])
            accumulate('latitude_deg',torch.rad2deg((lat-gt_lat).abs())[0][valid])

    result = {}
    for i in range(len(frames)-1):
        s, t = frames[i:i+2]
        if (s.get('camera_c2w') is None or t.get('camera_c2w') is None
            or signed_depth[i] is None or signed_depth[i+1] is None):
            continue
        y,x,v,u=visible_matches(s,t)
        diff=signed_depth[i][y,x]-signed_depth[i+1][v,u]
        accumulate('visible_warp_depth_gray_delta_mae',diff.abs())
    result.update({k:errors[k]/n for k,n in counts.items()})
    result['pixel_counts']=counts
    return result
