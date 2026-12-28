"""Single-frame depth and normal evaluation across five datasets."""
import torch
import torch.nn.functional as F

from .unified_eval import to_video, unified_prediction


DN_DATASETS = [
    ("nyuv2_labeled", 101),
    ("eth3d_dslr", 78),
    ("arkitscenes", 100),
    ("tartanair_ground", 100),
    ("virtual_kitti2", 100),
]


def score_depth_physical(pred_rgb, gt_z, mask):
    """Standard affine-invariant disparity alignment (positive-scale least-squares) -> AbsRel & Delta1."""
    pred_d = pred_rgb.float().cpu().mean(0)
    z = gt_z.float().cpu()
    m = mask.bool().cpu() & torch.isfinite(z) & (z > 1e-3) & torch.isfinite(pred_d)
    if int(m.sum()) < 64:
        return None
    x = pred_d[m].double()
    y = (1.0 / z[m].double())
    # Robust least-squares on [2%, 98%] inlier range (standard MiDaS/Marigold protocol)
    lo, hi = torch.quantile(y, 0.02), torch.quantile(y, 0.98)
    inlier = (y >= lo) & (y <= hi)
    if int(inlier.sum()) >= 32:
        xi, yi = x[inlier], y[inlier]
    else:
        xi, yi = x, y
    xm, ym = xi.mean(), yi.mean()
    var = ((xi - xm) ** 2).sum().clamp_min(1e-12)
    a = (((xi - xm) * (yi - ym)).sum() / var).clamp_min(1e-6)
    b = ym - a * xm
    pred_disp = (a * x + b).clamp_min(1e-4)
    pred_z = 1.0 / pred_disp
    gt_v = z[m].double()
    # Clamp pred_z to reasonable physical range [0.05*min_gt, 20*max_gt]
    pred_z = pred_z.clamp(min=float(gt_v.min()) * 0.05, max=float(gt_v.max()) * 20.0)
    absrel = float(((pred_z - gt_v).abs() / gt_v).mean())
    ratio = torch.maximum(pred_z / gt_v, gt_v / pred_z)
    delta1 = float((ratio < 1.25).float().mean())
    return dict(absrel=absrel, delta1=delta1)


def score_normal_physical(pred_rgb, gt_rgb, mask):
    m = mask.bool().cpu()
    if int(m.sum()) < 64:
        return None
    p = F.normalize(pred_rgb.float().cpu() - 0.5, dim=0)
    g = F.normalize(gt_rgb.float().cpu() - 0.5, dim=0)
    ang = torch.rad2deg(torch.acos((p * g).sum(0).clamp(-1.0, 1.0)))[m]
    return dict(
        mean_deg=float(ang.mean()),
        median_deg=float(ang.median()),
        pct_11_25=float((ang < 11.25).float().mean()),
        pct_22_5=float((ang < 22.5).float().mean()),
    )


def eval_dn_frame(model, f, pref_tuple, ds_name, idx):
    hidden, tags, _ = pref_tuple
    rgb = to_video([f["rgb"]])
    with torch.inference_mode():
        out = unified_prediction(model, rgb, hidden, tags, ("depth", "normal"))
    rec = dict(dataset=ds_name, index=int(idx), id=f["id"])
    if "depth" in f["images"] and f["masks"]["depth"].any():
        dm = f["masks"]["depth"]
        rec["depth_mae"] = float((out["depth"][0].cpu() - f["images"]["depth"]).abs()[:, dm].mean())
        dp = score_depth_physical(out["depth"][0], f["z"], dm)
        if dp:
            rec.update(dp)
    if "normal" in f["images"] and f["masks"]["normal"].any():
        nm = f["masks"]["normal"]
        rec["normal_mae"] = float((out["normal"][0].cpu() - f["images"]["normal"]).abs()[:, nm].mean())
        np_m = score_normal_physical(out["normal"][0], f["images"]["normal"], nm)
        if np_m:
            rec.update(np_m)
    return rec
