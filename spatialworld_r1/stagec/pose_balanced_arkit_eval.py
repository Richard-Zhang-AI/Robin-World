"""Load and verify sealed ARKitScenes pose-balanced video inputs."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from .clip_data import J, VIDEO_PROTOCOL, shared_bounds, video_depth_target
from .paths import DataPaths
from .unified_eval import digest
from spatialworld_r1_state.understanding.maps import FIELD_RANGE, world_up

D = None


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def native_inputs(row,hw):
    if D is None:
        raise RuntimeError('Confirmation input directory has not been configured')
    file=DataPaths(D)(row['inputs'])
    if digest(file)!=row['inputs_sha256']:raise ValueError('Changed capture payload')
    with np.load(file,allow_pickle=False) as f:
        rgb,z,k,p,stamps=(f[x].copy() for x in ('rgb','depth_mm','k','poses','stamps'))
    if not np.allclose(np.array(stamps,float),p[:,0],rtol=0,atol=.0011) or not np.all(np.diff(p[:,0])>0):raise ValueError('Pose mismatch')
    source_h,source_w=rgb.shape[1:3]
    if not all(tuple(a[:2])==(source_w,source_h) for a in k) or z.shape!=rgb.shape[:3] or z.dtype!=np.uint16:raise ValueError('Bad calibration dimensions')
    # A common centered, square-pixel camera for all eight frames. Project native RGB
    # and aligned metric Z without virtual rotation, depth-scale changes or extrapolation.
    H,W=hw
    # Choose the widest native raster whose isotropic fit has an exact integer
    # width and symmetric padding (e.g. 255x192 -> 340x256 with 22px sides).
    # Apple uses integer-index centers; the production K multiplies x+.5,y+.5.
    h=source_h
    w=next(i for i in range(source_w,source_w-32,-1) if (i*H)%h==0 and (W-i*H//h)%2==0 and i*H//h<=W)
    xc,yc=(w-1)/2,(h-1)/2
    focal=max(max(ki[2]*xc/min(ki[4]-1,source_w-2-ki[4]),ki[3]*yc/min(ki[5]-1,source_h-2-ki[5])) for ki in k)
    K=np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]],dtype=np.float32)
    yy,xx=np.mgrid[0:h,0:w].astype('f')
    rx,ry=(xx-xc)/focal,(yy-yc)/focal
    raw=[];cs=[];angles=[];qerr=[]
    for i,(im,dep,ki,pose) in enumerate(zip(rgb,z,k,p)):
        if hashlib.sha256(im.tobytes()).hexdigest()!=row['native_rgb_sha256'][i]:raise ValueError('Decoded source RGB differs')
        x=rx*ki[2]+ki[4];y=ry*ki[3]+ki[5]
        if x.min()<0 or y.min()<0 or x.max()>source_w-1 or y.max()>source_h-1:raise ValueError('Rectified ray leaves image')
        c=cv2.remap(im,x.astype('f'),y.astype('f'),cv2.INTER_LINEAR)
        zz=cv2.remap(dep,x.astype('f'),y.astype('f'),cv2.INTER_NEAREST).astype('f')*.001
        rr=cv2.Rodrigues(pose[1:4])[0];tt=pose[4:7]
        T=np.eye(4);T[:3,:3]=rr.T;T[:3,3]=-rr.T@tt
        up=rr@np.array([0.,0.,1.])
        roll=np.degrees(np.arctan2(-up[0],-up[1]));pitch=np.degrees(np.arcsin(np.clip(up[2],-1,1)))
        vfov=np.degrees(2*np.arctan(h/(2*focal)))
        canonical=world_up(torch.tensor([roll]),torch.tensor([pitch]))[0].numpy()
        if not np.allclose(up,canonical,atol=2e-6) or not np.isclose(np.linalg.det(T[:3,:3]),1.,atol=1e-6):raise ValueError('Camera sign or inversion mismatch')
        qerr.append(float(np.max(np.abs((x-ki[4])/ki[2]-rx)))+float(np.max(np.abs((y-ki[5])/ki[3]-ry))))
        cs.append(T.astype('f'));angles.append([float(roll),float(pitch),float(vfov)]);raw.append((c,zz,K,None))
    bounds=shared_bounds(raw);out=[];phys=[]
    J.HEIGHT,J.WIDTH=H,W
    for i,((im,zz,kk,_),T,angle) in enumerate(zip(raw,cs,angles)):
        s=J.fit(im,zz,kk,angle,True,'central',None);video_depth_target(s,zz,None,bounds,(H,W))
        # Match canonical output-grid centers to an independent dot product with +Z
        # in world coordinates, through resized K, rather than deriving pitch twice.
        gy,gx=np.mgrid[0:H,0:W]
        fitted=s['K'].numpy()
        nx=(gx+.5-fitted[0,2])/fitted[0,0];ny=(gy+.5-fitted[1,2])/fitted[1,1]
        rays=np.stack((nx,ny,np.ones_like(nx)),axis=-1);rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
        expected=np.rad2deg(np.arcsin(np.clip(rays@T[2,:3],-1,1)))
        pred=(s['images']['camera'][2].numpy()-.5)/FIELD_RANGE*90
        mask=s['masks']['camera'].numpy();error=np.abs(pred-expected)[mask].max()
        if not (error<.001 and abs(fitted[0,0]/fitted[1,1]-1)<1e-6):raise ValueError(f'Independent world-ray projection differs by {error:.5f} deg')
        s.update(id=row['ids'][i],source='arkitscenes',track=row['track'],group=row['group'],split='development',pack='apple-new-training-visits',frame_id=int(round(float(stamps[i])*1e6)),timestamp_seconds=float(stamps[i]),
                 clip_bounds=bounds,protocol=VIDEO_PROTOCOL,record_sha256=hashlib.sha256(f'{row["inputs_sha256"]}:{i}'.encode()).hexdigest(),rgb_sha256=hashlib.sha256(s['rgb'].numpy().tobytes()).hexdigest(),camera_c2w=torch.from_numpy(T))
        # Record physical plane orientation and height relative to the optical center.
        points=np.stack((rx*zz,ry*zz,zz),axis=-1)
        valid=(zz[1:-1,1:-1]>0)&(zz[2:,1:-1]>0)&(zz[:-2,1:-1]>0)&(zz[1:-1,2:]>0)&(zz[1:-1,:-2]>0)
        n=np.cross(points[1:-1,2:]-points[1:-1,:-2],points[2:,1:-1]-points[:-2,1:-1])
        norm=np.linalg.norm(n,axis=-1);normal=np.abs(n@T[2,:3])/np.maximum(norm,1e-9)
        heights=points[1:-1,1:-1]@T[2,:3]
        flat=valid&(normal>.9)&(norm>1e-9)
        phys.append(dict(world_ray_max_error_deg=float(error),floor_like_below_m07=int((flat&(heights<-.7)).sum()),ceiling_like_above_m07=int((flat&(heights>.7)).sum()),center_elevation_deg=angle[1]))
        out.append(s)
    if max(qerr)>1e-5:raise ValueError('Input ray reprojection failed')
    return out,angles,phys


def check_frames(row,hw):
    fs,_,_=native_inputs(row,hw)
    for key,actual in [('rgb',[f['rgb_sha256'] for f in fs]),('gt_camera',[tensor_hash(f['images']['camera']) for f in fs]),('mask_camera',[tensor_hash(f['masks']['camera']) for f in fs]),('record',[f['record_sha256'] for f in fs])]:
        if row[key]!=actual:raise ValueError('Frozen cohort changed: '+key)
    return fs
