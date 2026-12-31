"""Read canonical records and build RGB-bound geometry targets."""
import hashlib, io
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .protocol import encode_targets, resample_intrinsics, PROTOCOL
from spatialworld_r1_state.understanding.maps import camera_map
from spatialworld_r1_state.understanding.teacher import depth_image, normal_image


HEIGHT,WIDTH=320,512


def digest(b):return hashlib.sha256(b).hexdigest()


@lru_cache(maxsize=4)
def native_array(root):return np.load(Path(root)/'depth_m.npy',mmap_mode='r')


def load_record(r, resolve=None):
 resolve = resolve or (lambda value: Path(value))
 if r['kind']=='tar':
  shard=resolve(r['shard'])
  if not shard.is_file() and r.get('archive_conversion_complete_at_selection') is False:shard=shard.with_suffix('.tar.writing')
  with shard.open('rb') as f:
   f.seek(r['rgb_offset']);rb=f.read(r['rgb_bytes']);f.seek(r['npz_offset']);zb=f.read(r['npz_bytes'])
  if digest(rb)!=r['rgb_sha256'] or digest(zb)!=r['npz_sha256']:raise ValueError('tar sample integrity mismatch')
  with np.load(io.BytesIO(zb),allow_pickle=False) as g:z=g['z'].copy()
  rgb=np.array(Image.open(io.BytesIO(rb)).convert('RGB'))
 elif r['kind']=='native':
  rgb=np.array(Image.open(resolve(r['rgb_path'])).convert('RGB'));z=np.array(native_array(str(resolve(r['root'])))[r['depth_index']],copy=True)
  if digest(rgb.tobytes())!=r['rgb_sha256'] or digest(z.astype('<f4',copy=False).tobytes())!=r['z_sha256']:raise ValueError('native frame changed after sealing')
 elif r['kind']=='static':
  rgb=np.array(Image.open(resolve(r['rgb_path'])).convert('RGB'))
  with np.load(resolve(r['geometry']),allow_pickle=False) as g:z=g['z'].copy()
  if digest(rgb.tobytes())!=r['rgb_sha256'] or digest(z.astype('<f4',copy=False).tobytes())!=r['z_sha256']:raise ValueError('static frame changed after sealing')
 elif r['kind']=='camera':
  rb=resolve(r['rgb_path']).read_bytes()
  if digest(rb)!=r['file_sha256']:raise ValueError('camera frame changed after sealing')
  rgb=np.array(Image.open(io.BytesIO(rb)).convert('RGB'));z=None
 else:raise ValueError('unknown canonical record kind '+r['kind'])
 return rgb,z,np.array(r['K'],np.float32) if r['K'] is not None else None


def fit(rgb,z,k,camera=None,normal_supervision=True,normal_method='central',depth_aux=None):
 h,w=rgb.shape[:2];s=min(HEIGHT/h,WIDTH/w);hh,ww=round(h*s),round(w*s);y,x=(HEIGHT-hh)//2,(WIDTH-ww)//2
 rgb_model=np.zeros((HEIGHT,WIDTH,3),np.uint8);rgb_model[y:y+hh,x:x+ww]=np.array(Image.fromarray(rgb).resize((ww,hh),Image.Resampling.BICUBIC))
 kk=resample_intrinsics(torch.from_numpy(k),scale_x=ww/w,scale_y=hh/h,offset_x=x,offset_y=y) if k is not None else None
 roi=torch.zeros(HEIGHT,WIDTH,dtype=torch.bool);roi[y:y+hh,x:x+ww]=True
 images={};masks={};normal_gt=None
 def resize(a,mode):
  dims=a.ndim
  v=a[None,None].float() if dims==2 else a[None].float()
  v=F.interpolate(v,(hh,ww),mode=mode,**({'align_corners':False} if mode=='bilinear' else {}))[0]
  o=torch.zeros((*v.shape[:-2],HEIGHT,WIDTH),dtype=v.dtype);o[...,y:y+hh,x:x+ww]=v
  return o[0] if dims==2 else o
 if z is not None:
  zz=torch.from_numpy(z.astype(np.float32,copy=False))[None];valid=torch.isfinite(zz)&(zz>0)
  if normal_supervision:
   if k is None:raise ValueError('Normals require verified intrinsics')
   targets=encode_targets(zz,valid,torch.from_numpy(k)[None],normal_relative_jump=.05,normal_method=normal_method)
  else:targets=dict(depth=depth_image(torch.where(valid,zz,1.),valid),depth_valid=valid)
  codec_valid=valid
  if depth_aux is not None:
   auxiliary=torch.from_numpy(depth_aux.astype(np.float32,copy=False))[None]
   if auxiliary.shape!=zz.shape or not torch.isfinite(auxiliary).all():raise ValueError('Invalid publisher depth auxiliary')
   filled=torch.where(valid,zz,auxiliary);codec_valid=torch.isfinite(filled)&(filled>0)
   inverse=torch.where(valid,zz.clamp_min(1e-8).reciprocal(),torch.nan).flatten(1)
   lo,hi=[torch.nanquantile(inverse,q,dim=1) for q in (.02,.98)]
   targets['depth']=depth_image(torch.where(codec_valid,filled,1.),codec_valid,low=lo,high=hi)
  for name in ['depth']+(['normal'] if normal_supervision else []):
   native_valid=targets[name+'_valid'][0]
   valid_mask=resize(native_valid,mode='nearest')>.5
   if name=='normal':
    coverage=resize(native_valid,mode='bilinear')
    vectors=targets['normals'][0].permute(2,0,1)*native_valid[None]
    normal_gt=F.normalize(resize(vectors,mode='bilinear')/coverage[None].clamp_min(1e-6),dim=0)
    valid_mask &= coverage>.5
    img=normal_image(normal_gt.permute(1,2,0)[None],valid_mask[None])[0]
   else:
    image_valid=codec_valid[0] if depth_aux is not None else native_valid
    coverage=resize(image_valid,mode='bilinear')
    img=resize(targets[name][0]*image_valid[None],mode='bilinear')/coverage[None].clamp_min(1e-6)
    image_mask=resize(image_valid,mode='nearest')>.5
    valid_mask &= coverage>.25
    img=torch.where(image_mask[None]&(coverage[None]>.01),img,.5)
    if depth_aux is None:img=torch.where(valid_mask[None],img,.5)
   images[name]=img;masks[name]=valid_mask
  z_model=resize(zz[0],mode='nearest')
 else:z_model=torch.zeros(HEIGHT,WIDTH)
 camera_model=None
 if camera is not None:
  if kk is None:raise ValueError('Camera targets require known intrinsics')
  camera_model=torch.tensor(camera,dtype=torch.float32);camera_model[2]=torch.rad2deg(2*torch.atan(torch.tensor(HEIGHT)/(2*kk[1,1])))
  images['camera']=camera_map(camera_model[None],HEIGHT,WIDTH)[0];masks['camera']=roi
 return dict(rgb=torch.from_numpy(rgb_model).permute(2,0,1).contiguous(),K=kk,images=images,masks=masks,z=z_model,normal_gt=normal_gt,camera_deg=camera_model,roi=roi,depth_auxiliary_for_codec=depth_aux is not None)
