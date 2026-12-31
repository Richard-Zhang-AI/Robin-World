"""RGB-only inputs and masked geometry targets for the shared single-frame and video head."""
import bisect
import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import joint_data as J
from .paths import DataPaths
from spatialworld_r1_state.understanding.teacher import depth_image

TEMPORAL = {'tartanair_ground', 'tartanair_v1_official_hf', 'omniworld_game',
            'scenenet_rgbd', 'virtual_kitti2', 'tum_mcap', 'arkitscenes'}
LENGTHS = (1, 2, 4, 8, 16, 32)


def identity(record):
    track, frame = record['id'].rsplit('/', 1)
    if record['source'] == 'arkitscenes':
        frame = round(float(frame.rsplit('_', 1)[1]) * 1e6)
    elif record['source'] == 'tum_mcap':
        frame = round(float(frame) * 1e6)
    return track, int(frame)


_FIT_LOCK = threading.Lock()


SINGLE_PROTOCOL = 'imago_geometry_per_frame_v1'


VIDEO_PROTOCOL = 'imago_geometry_clip_inverse_q02_q98_v1'


def shared_bounds(raw_frames):
    # Measure only source-native registered Z, before resizing. There is no padding,
    # inpainted depth or equalization of frame sizes in the quantile population.
    inverse = []
    for _, z, _, _ in raw_frames:
        if z is None:
            raise ValueError('Temporal RGB-D frame missing depth')
        values = z[np.isfinite(z) & (z > 0)].astype(np.float32, copy=False)
        if values.size < 16:
            raise ValueError('Temporal frame has too few valid depth pixels')
        inverse.append(np.reciprocal(values))
    # NumPy uses linear interpolation and supports crops larger than torch.quantile's 2^24 limit.
    lo, hi = np.quantile(np.concatenate(inverse), (.02, .98))
    if not np.isfinite((lo, hi)).all():
        raise ValueError('Nonfinite clip depth bounds')
    return float(lo), float(hi)


def video_depth_target(sample, z, aux, bounds, hw):
    # Match the production encoder and normalized mask-weighted resize in J.fit.
    # Distance, normals, camera maps, intrinsics, RGB, and their masks remain in
    # the legacy camera frame. Only the two depth encoder bounds depend on time.
    z = torch.from_numpy(np.asarray(z, dtype=np.float32))
    valid = torch.isfinite(z) & (z > 0)
    codec_z = z if aux is None else torch.where(valid, z, torch.from_numpy(aux.astype(np.float32,copy=False)))
    codec_valid = torch.isfinite(codec_z) & (codec_z > 0)
    native = depth_image(torch.where(codec_valid,codec_z,1.)[None], codec_valid[None],
                         low=bounds[0], high=bounds[1])[0]
    height,width = hw
    scale = min(height/z.shape[0],width/z.shape[1])
    size = (round(z.shape[0]*scale),round(z.shape[1]*scale))
    y,x = (height-size[0])//2,(width-size[1])//2
    cover = F.interpolate(codec_valid[None,None].float(),size,mode='bilinear',align_corners=False)[0]
    resized = F.interpolate((native*codec_valid)[None],size,mode='bilinear',align_corners=False)[0]/cover.clamp_min(1e-6)
    visible = F.interpolate(codec_valid[None,None].float(),size,mode='nearest')[0]>.5
    depth = torch.full((3,height,width),.5,dtype=torch.float32)
    depth[:,y:y+size[0],x:x+size[1]] = torch.where(visible & (cover>.01),resized,.5)
    if aux is None:
        depth = torch.where(sample['masks']['depth'][None],depth,.5)
    # A degenerate constant disparity cannot define clip-relative supervision.
    if bounds[1]-bounds[0] <= 1e-4:
        sample['masks']['depth'] = torch.zeros_like(sample['masks']['depth'])
    sample['images']['depth'] = depth


@lru_cache(maxsize=16)
def native_cameras(root):
    path = Path(root)/'cameras.npz'
    with np.load(path,allow_pickle=False) as data:
        return (data['source_frame_indices'].copy(), data['camera_c2w'].copy(), data['camera_K'].copy())


class ClipStore:
    def __init__(self,root,height=512,width=768):
        self.root=Path(root)
        self.hw=(int(height),int(width))
        self.paths=DataPaths(self.root)
        self.catalog=(self.root/'clip-index.json').read_bytes()
        self.catalog_sha256=hashlib.sha256(self.catalog).hexdigest()
        self.packs=[]
        for name,ref in sorted(json.loads(self.catalog)['packs'].items(),key=lambda x:x[0]!='base'):
            directory=self.paths(ref['path'])
            raw=(directory/'index.json').read_bytes()
            if hashlib.sha256(raw).hexdigest()!=ref['sha256']:
                raise ValueError('Index descriptor checksum mismatch: '+name)
            self.packs.append((name,directory,json.loads(raw)))
        self._index={}

    def sources(self, split, frames=8):
        return sorted({s for _,_,p in self.packs for s,d in p['splits'].get(split,{}).items()
                       if d['counts'].get(str(frames),0)>0})

    def count(self, split, source, frames=8):
        if frames not in LENGTHS:
            raise ValueError(f'Unsupported clip length {frames}, choose one of {LENGTHS}')
        return sum(p['splits'].get(split,{}).get(source,{}).get('counts',{}).get(str(frames),0)
                   for _,_,p in self.packs)

    def _positions(self, split, source, index, frames):
        if index < 0 or index >= self.count(split,source,frames):
            raise IndexError((split,source,index,frames))
        for name,directory,pack in self.packs:
            count=pack['splits'].get(split,{}).get(source,{}).get('counts',{}).get(str(frames),0)
            if index>=count:
                index-=count
                continue
            key=(name,split,source,frames)
            path=directory/split/source
            if key not in self._index:
                if frames==1:
                    self._index[key]=np.load(path/'singles.npy',mmap_mode='r')
                else:
                    lengths=np.load(path/'lengths.npy',mmap_mode='r')
                    self._index[key]=(np.load(path/'frames.npy',mmap_mode='r'), np.r_[0,lengths.cumsum()],
                                      np.r_[0,(lengths//frames).cumsum()], json.loads((path/'tracks.json').read_text()))
            if frames==1:
                offsets=[int(self._index[key][index])]
                group=None
            else:
                offsets,starts,cumulative,groups=self._index[key]
                segment=bisect.bisect_right(cumulative,index)-1
                start=int(starts[segment]+(index-cumulative[segment])*frames)
                offsets=offsets[start:start+frames]
                group=groups[segment]
            manifest=self.paths(pack['manifests'][split]['path'])
            original=Path(pack['manifests'][split]['path'])
            if not manifest.is_file() and not original.is_absolute() and (directory/original).is_file():
                manifest=directory/original
            return name,manifest,group,offsets
        raise IndexError(index)

    def records(self,split,source,index,frames=8):
        pack,manifest,group,offsets=self._positions(split,source,index,frames)
        records=[]
        with open(manifest,'rb') as f:
            for position in offsets:
                f.seek(int(position))
                r=json.loads(f.readline())
                if r['split']!=split or r['source']!=source or r['protocol']!=SINGLE_PROTOCOL:
                    raise ValueError('Index record identity changed')
                if frames>1 and identity(r)[0]!=group:
                    raise ValueError('Sequence crosses camera/shot')
                records.append(r)
        return pack,group,records

    def load(self,split,source,index,frames=8):
        pack,group,records=self.records(split,source,index,frames)
        raw=[]
        for r in records:
            rgb,z,k=J.load_record(r,resolve=self.paths)
            aux=None
            if r.get('depth_codec_fill_key'):
                with np.load(self.paths(r['geometry']),allow_pickle=False) as g:
                    aux=g[r['depth_codec_fill_key']].copy()
            if z is not None and rgb.shape[:2]!=z.shape:
                raise ValueError('RGB/depth spatial grid mismatch '+r['id'])
            raw.append((rgb,z,k,aux))
        if len({item[0].shape[:2] for item in raw})>1:
            raise ValueError('Frame dimensions change within clip')
        bounds=shared_bounds(raw) if frames>1 else None
        results=[]
        for r,(rgb,z,k,aux) in zip(records,raw):
            with _FIT_LOCK:
                J.HEIGHT,J.WIDTH=self.hw
                s=J.fit(rgb,z,k,r.get('camera_deg'),r.get('normal_supervision',True),
                        r.get('normal_method','central'),aux)
            if bounds is not None:
                video_depth_target(s,z,aux,bounds,self.hw)
            track,frame=identity(r) if source in TEMPORAL else (r.get('group',r['id']),None)
            s.update(id=r['id'],source=source,track=track,group=r.get('group',r.get('grp',track)),
                     pack=pack,frame_id=frame,timestamp_seconds=frame/1e6 if source in ('arkitscenes','tum_mcap') else None,
                     clip_bounds=bounds,split=split,protocol=VIDEO_PROTOCOL if frames>1 else SINGLE_PROTOCOL,
                     record_sha256=hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                     rgb_sha256=hashlib.sha256(s['rgb'].numpy().tobytes()).hexdigest())
            s['camera_c2w']=None
            if r['kind']=='native' and source.startswith('tartan'):
                ids,transforms,ks=native_cameras(str(self.paths(r['root'])))
                i=r['depth_index']
                if int(ids[i])!=frame or not np.allclose(ks[i] if ks.ndim==3 else ks,k,atol=1e-4):
                    raise ValueError('Pose/frame/intrinsics binding failed '+r['id'])
                pose=np.asarray(transforms[i],dtype=np.float32)
                if pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1],atol=1e-4):
                    raise ValueError('Invalid camera pose '+r['id'])
                s['camera_c2w']=torch.from_numpy(pose.copy())
            results.append(s)
        return results
