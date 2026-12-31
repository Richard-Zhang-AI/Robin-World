"""Frozen-release training for the existing Gaussian head and spatial pool only."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F


BASE_FILES = ('experts.safetensors', 'predictor.pt', 'bridges.pt', 'dense.safetensors', 'pc_bridge.pt')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def base_manifest(release):
    return {name: {'sha256': file_hash(release / name), 'bytes': (release / name).stat().st_size}
            for name in BASE_FILES}


def scene_depth(depth, K, c2w, orbit):
    """Scale DA3 pseudo-depth at the projected subject, never the background median.

    The calibrated anchor supplies a surface-to-axis offset; holding that offset
    across views is a scene-scale prior, not sensor metric-depth ground truth.
    """
    center = depth.new_tensor(orbit['subject_center_anchor'])
    camera_center = c2w[:3, :3].T @ (center - c2w[:3, 3])
    uv = K @ camera_center
    uv = uv[:2] / uv[2]
    u, v = uv.tolist()
    height, width = depth.shape[-2:]
    if not (math.isfinite(u) and math.isfinite(v) and 0 <= u < 1 and 0 <= v < 1):
        raise RuntimeError('calibrated subject center is outside the training image')
    x, y = int(u * width), int(v * height)
    patch = depth[..., max(0, y - 18):y + 19, max(0, x - 18):x + 19]
    offset = float(orbit['subject_center_anchor'][2]) - float(orbit['anchor_surface_z'])
    surface_z = (camera_center[2] - offset).clamp(min=0.35)
    return depth * (surface_z / patch.median().clamp(min=1e-6))


def sample_views(n_frames, rng):
    """Count cached context frame zero inside N, with a real future anchor."""
    query = rng.randrange(n_frames // 3, 2 * n_frames // 3)
    n = rng.randint(2, 6)
    anchors = [0, rng.randrange(query + 4, n_frames)]
    remaining = [f for f in range(n_frames) if f not in anchors and abs(f - query) >= 4]
    anchors = sorted(anchors + rng.sample(remaining, n - 2))
    assert len(set(anchors)) == n and anchors[0] == 0 and max(anchors) > query
    assert all(abs(f - query) >= 4 for f in anchors)
    return query, anchors


def train_heads(cfg):
    from .world import WorldGeometry
    from .train import Events, allreduce_mean
    from ..data.dataset import select_rows
    from ..models.sparse import load_frame_latents
    from ..training.objective import state_loss

    rank = int(__import__('os').environ.get('RANK', '0'))
    local_rank = int(__import__('os').environ.get('LOCAL_RANK', '0'))
    world_size = int(__import__('os').environ.get('WORLD_SIZE', '1'))
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group('nccl', device_id=device)
    torch.manual_seed(cfg.seed)
    release = Path(cfg.dense_checkpoint)
    if release.name != 'imago_v1_unified' or Path(cfg.p30_checkpoint) != release:
        raise ValueError('heads-only stage must load all existing modules from imago_v1_unified')
    old_lrs = [cfg.lr_predictor, cfg.lr_adapters, cfg.lr_bridges, cfg.lr_dense,
               cfg.lr_embed, cfg.lr_pc_bridge, cfg.lr_pc_hidden, cfg.lr_gen_lora]
    if any(old_lrs) or cfg.gen_lora_rank or cfg.bt_v2 or cfg.mv_3dgs_start_step != 0:
        raise ValueError('frozen base / no LoRA / Gaussian supervision from step zero are required')
    if cfg.n_spatial_anchors != 0 or (cfg.spatial_anchor_min, cfg.spatial_anchor_max) != (2, 6):
        raise ValueError('bidirectional N=2..6 is required')
    if not 1 <= cfg.heads_batch_size <= 8:
        raise ValueError('heads_batch_size must be between 1 and 8')
    run = Path(cfg.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    events = Events(cfg, run, rank == 0)
    manifest = base_manifest(release)
    old_manifest = run / 'base_manifest.json'
    if old_manifest.exists() and json.loads(old_manifest.read_text()) != manifest:
        raise RuntimeError('frozen release changed since this run started')
    if rank == 0:
        old_manifest.write_text(json.dumps(manifest, indent=2))
    world = WorldGeometry.load(cfg.p30_config, cfg.p30_checkpoint, cfg.dense_checkpoint,
                               device=device, release_only=True)
    frozen_modules = {'predictor': world.predictor, 'bridges': world.bridges,
                      'dense': world.dense, 'pc_bridge': world.pc_bridge}
    if world.teacher is not None:
        frozen_modules['teacher'] = world.teacher.net
    frozen = {}
    for name, module in frozen_modules.items():
        module.eval()
        for pname, param in module.named_parameters():
            param.requires_grad_(False)
            param.grad = None
            frozen[id(param)] = (f'{name}.{pname}', param, param._version)
    def check_frozen():
        bad = [name for name, p, version in frozen.values()
               if p.requires_grad or p.grad is not None or p._version != version]
        if bad:
            raise RuntimeError(f'frozen parameters acquired gradients or changed: {bad[:4]}')

    pool = world.enable_spatial_context()
    head = world.enable_gs_head()
    pool.train()
    head.train()
    groups = {'gs_head': list(head.parameters()), 'spatial_pool': list(pool.parameters())}
    ids = [{id(p) for p in group} for group in groups.values()]
    if ids[0] & ids[1] or (ids[0] | ids[1]) & frozen.keys():
        raise RuntimeError('new-module and frozen parameter sets overlap')
    for params in groups.values():
        for p in params:
            p.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {'params': groups['gs_head'], 'lr': cfg.lr_gs_head, 'name': 'gs_head'},
        {'params': groups['spatial_pool'], 'lr': cfg.lr_spatial_pool, 'name': 'spatial_pool'},
    ], betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    if {id(p) for g in optimizer.param_groups for p in g['params']} != ids[0] | ids[1]:
        raise RuntimeError('optimizer membership is not exactly the two new modules')
    checkpoints = run / 'checkpoints'
    complete = sorted(p for p in checkpoints.glob('step-*') if (p / 'state.json').is_file())
    start = 0
    if complete:
        if not cfg.resume_heads:
            raise RuntimeError('refusing to resume any existing S4 run without resume_heads=true')
        last = complete[-1]
        state = json.loads((last / 'state.json').read_text())
        if not state.get('heads_only') or state['base_manifest'] != manifest:
            raise RuntimeError('checkpoint is not from this frozen-release heads stage')
        head.load_state_dict(torch.load(last / 'gs_head.pt', weights_only=True, map_location=device), strict=True)
        pool.load_state_dict(torch.load(last / 'spatial_pool.pt', weights_only=True, map_location=device), strict=True)
        optimizer.load_state_dict(torch.load(last / 'optimizer.pt', weights_only=True, map_location=device))
        start = int(state['step'])
        print(f'[heads-resume] rank={rank} checkpoint={last} step={start} '
              'heads_strict=1 optimizer_restored=1', flush=True)
        if start > cfg.max_steps:
            raise ValueError('heads checkpoint exceeds configured max_steps')
    rows = select_rows(world.config, world.config.data.train_split)
    rows = [r for r in rows if r.get('source') == 'orbit_ring_gt'
            and r.get('orbit', {}).get('category') in ('dl3dv', 'uco3d')
            and len(r.get('orbit', {}).get('view_center_frames', [])) >= 150]
    if not rows:
        raise RuntimeError('no calibrated continuous DL3DV/uCO3D training rows')
    buckets = {c: [r for r in rows if r['orbit']['category'] == c] for c in ('dl3dv', 'uco3d')}
    if not all(buckets.values()):
        raise RuntimeError('both calibrated continuous categories are required')
    events.log('setup', start, heads_only=1, gen_lora_rank=0, frozen_params=len(frozen),
               gs_head_params=sum(p.numel() for p in groups['gs_head']),
               spatial_pool_params=sum(p.numel() for p in groups['spatial_pool']),
               train_dl3dv=len(buckets['dl3dv']), train_uco3d=len(buckets['uco3d']),
               mv_3dgs_start_step=0, max_steps=cfg.max_steps, spatial_context_dim=pool.context_dim,
               heads_batch_size=cfg.heads_batch_size, effective_batch=cfg.heads_batch_size * world_size)
    print(f'[heads-base] rank={rank} release={release} resume_step={start} optimizer=gs_head,spatial_pool '
          f'base_lrs=0 gen_lora=disabled VGGT=not_loaded', flush=True)
    rng = random.Random(cfg.seed + rank * 7919 + start)
    trainable = [p for values in groups.values() for p in values]

    def save(step, stats):
        if rank == 0:
            if base_manifest(release) != manifest:
                raise RuntimeError('base release bytes changed during training')
            temp = checkpoints / f'.tmp-step-{step:06d}'
            final = checkpoints / f'step-{step:06d}'
            temp.mkdir(parents=True, exist_ok=False)
            torch.save(head.state_dict(), temp / 'gs_head.pt')
            torch.save(pool.state_dict(), temp / 'spatial_pool.pt')
            torch.save(optimizer.state_dict(), temp / 'optimizer.pt')
            (temp / 'state.json').write_text(json.dumps({'step': step, 'heads_only': True,
                'base_manifest': manifest, 'config': dataclasses.asdict(cfg), 'stats': stats}, indent=2))
            temp.rename(final)
            print(f'[heads-save] step={step} checkpoint={final} frozen_file_hashes_unchanged=1', flush=True)
            for old in sorted(checkpoints.glob('step-*'))[:-cfg.keep_last]:
                shutil.rmtree(old)
        if world_size > 1:
            dist.barrier()

    def forward_example(row):
        item = world.item(row)
        n_frames = min(158, len(item['h3_tensors']['camera_c2w']))
        query, anchors = sample_views(n_frames, rng)
        n = len(anchors)
        tensors = item['h3_tensors']
        c2ws = tensors['camera_c2w'].to(device).float()
        Ks = tensors['camera_K'].to(device).float()
        if Ks.ndim == 2:
            Ks = Ks[None].expand(n_frames, -1, -1)
        with torch.no_grad():
            z = torch.stack([load_frame_latents(item['frames_path'], [f]) for f in anchors]).to(device).float()
        updated = dict(item)
        updated['context_b'] = pool(item['context_b'].to(device).float(), z,
                                    anchor_c2ws=c2ws[anchors], anchor_Ks=Ks[anchors])
        raw = world.predict(updated)
        sl = state_loss(raw, item['teacher'].to(device), item['teacher_valid'].to(device),
                        context_weight=cfg.context_loss_weight, beta=1.0).total
        packet = world.packet(updated, raw)
        rgbs, depths, invs = [], [], []
        with torch.no_grad():
            for i, f in enumerate(anchors + [query]):
                zi = z[i:i + 1] if i < n else load_frame_latents(item['frames_path'], [f]).unsqueeze(0).to(device).float()
                rgb = world.decode(zi)
                depth, _ = world.teacher.depth(rgb)
                depth = depth[:, None].float()
                depth = scene_depth(depth, Ks[f], c2ws[f], row['orbit'])
                inv = (1.0 / depth.clamp(min=0.1))
                # One scene scale, not a per-view min/max normalization.
                inv = (inv * float(row['orbit']['anchor_surface_z']) / 2.0).clamp(0.0, 1.0)
                rgbs.append(rgb.detach()); depths.append(depth.detach()); invs.append(inv.detach())
        out = head.render_metric_novel_view(rgbs[:n], invs[:n], depths[:n],
            list(Ks[anchors]), list(c2ws[anchors]), Ks[query], c2ws[query],
            stride=cfg.gs_render_stride, z_rgbs=[z[i:i + 1] for i in range(n)],
            jepa_state=packet.state, anchor_frame_indices=anchors)
        size = out['rendered_rgb'].shape[-2:]
        target = F.interpolate(rgbs[-1], size=size, mode='bilinear', align_corners=False)
        target_depth = F.interpolate(depths[-1], size=size, mode='bilinear', align_corners=False)
        rgb_loss = F.l1_loss(out['rendered_rgb'], target)
        depth_loss = ((out['rendered_depth'].clamp(min=0.1).log() - target_depth.clamp(min=0.1).log()).abs()
                      * (out['alpha'].detach() > 0.05)).mean()
        gs_loss = rgb_loss + 0.2 * depth_loss + out['reg_loss']
        loss = gs_loss + cfg.lambda_state * sl
        if not torch.isfinite(loss) or float(loss.detach()) <= 0:
            raise FloatingPointError('non-finite or zero heads training loss')
        metrics = torch.stack((loss.detach(), gs_loss.detach(), sl.detach(), rgb_loss.detach(),
                               depth_loss.detach(), (out['alpha'].detach() > 0.05).float().mean(),
                               loss.new_tensor(float(n))))
        return loss, metrics, n

    metric_names = ('loss', 'gs_loss', 'spatial_loss', 'rgb_loss', 'depth_loss', 'cond_visible', 'anchors')
    for step in range(start, cfg.max_steps):
        tick = time.monotonic()
        # Keep every example's real autograd graph until one mean-loss backward.
        # Sequential gradient accumulation would increase batch but not peak memory.
        examples = [forward_example(rng.choice(buckets[rng.choice(('dl3dv', 'uco3d'))]))
                    for _ in range(cfg.heads_batch_size)]
        loss = torch.stack([entry[0] for entry in examples]).mean()
        metrics = torch.stack([entry[1] for entry in examples]).mean(dim=0)
        anchor_counts = [entry[2] for entry in examples]
        loss.backward()
        check_frozen()
        allreduce_mean(trainable, world_size)
        if world_size > 1:
            dist.all_reduce(metrics)
            metrics.div_(world_size)
        stats = dict(zip(metric_names, metrics.cpu().tolist()))
        stats.update(bidirectional=1, cached_context_anchor_in_N=1, frozen_grad=0.0,
                     frozen_versions_changed=0.0, batch_size=cfg.heads_batch_size,
                     effective_batch=cfg.heads_batch_size * world_size,
                     anchors_min=min(anchor_counts), anchors_max=max(anchor_counts),
                     anchor_views=sum(anchor_counts), metrics_global_mean=1)
        snapshots = {name: [p.detach().clone() for p in params] for name, params in groups.items()} if step < start + 3 else {}
        for name, params in groups.items():
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            if not torch.isfinite(norm) or float(norm) <= 0:
                raise FloatingPointError(f'{name} gradient is zero or non-finite: {norm}')
            stats[f'grad_{name}'] = float(norm)
            stats[f'grad_clipped_{name}'] = float(torch.linalg.vector_norm(torch.stack(
                [p.grad.detach().float().norm() for p in params if p.grad is not None])))
        warmup = min(1.0, (step + 1) / max(1, cfg.warmup_steps))
        for group, lr in zip(optimizer.param_groups, (cfg.lr_gs_head, cfg.lr_spatial_pool)):
            group['lr'] = lr * warmup
        optimizer.step()
        check_frozen()
        for name, values in snapshots.items():
            change = max(float((p.detach() - before).abs().max()) for p, before in zip(groups[name], values))
            if change <= 0 or not math.isfinite(change):
                raise RuntimeError(f'{name} did not actually update')
            stats[f'update_{name}'] = change
        optimizer.zero_grad(set_to_none=True)
        stats['step_s'] = time.monotonic() - tick
        stats['mem_gb'] = torch.cuda.max_memory_allocated(device) / 2**30
        if (step + 1) % cfg.log_every == 0 or step < start + 3:
            events.log('train', step + 1, **stats)
            print(f'[heads-rank] rank={rank} step={step + 1} frozen_grad=0 '
                  f'gs_grad={stats["grad_gs_head"]:.8g} spatial_grad={stats["grad_spatial_pool"]:.8g} '
                  f'finite=1 anchors={anchor_counts[-1]} bidirectional=1 '
                  f'batch_size={cfg.heads_batch_size} effective_batch={cfg.heads_batch_size * world_size} '
                  f'anchors_min={min(anchor_counts)} anchors_max={max(anchor_counts)} '
                  f'anchor_views={sum(anchor_counts)} mem_gb={stats["mem_gb"]:.3f}', flush=True)
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.max_steps:
            save(step + 1, stats)
        del examples, loss, metrics, snapshots
    if rank == 0:
        if base_manifest(release) != manifest:
            raise RuntimeError('base release bytes changed before completion')
        if cfg.publish_heads:
            final = checkpoints / f'step-{cfg.max_steps:06d}'
            for name in ('gs_head.pt', 'spatial_pool.pt'):
                target = release / f'.heads-stage-{name}'
                shutil.copy2(final / name, target)
                target.replace(release / name)
            if base_manifest(release) != manifest:
                raise RuntimeError('publishing new heads changed an existing base file')
            print(f'[heads-publish] wrote only gs_head.pt, spatial_pool.pt to {release}', flush=True)
        done = {'step': cfg.max_steps, 'published': cfg.publish_heads, 'base_manifest': manifest}
        (run / 'COMPLETED.json').write_text(json.dumps(done, indent=2))
        print(f'[heads-complete] step={cfg.max_steps} published={int(cfg.publish_heads)}', flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
