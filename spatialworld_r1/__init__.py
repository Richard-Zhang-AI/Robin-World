"""SpatialWorld-R1 unified release package."""

from .config import (
    ADAPTER_SLOTS,
    EXPECTED_SHA256,
    REPO_ROOT,
    VENDOR_DIR,
    ReleasePaths,
    resolve_release_paths,
)
from .backbone import (
    SpatialWorldR1GeometryBackbone,
    generation_route,
    load_geometry_slot,
    understanding_route,
)
from .bullet_time import (
    BulletTimeCondition,
    ObservedSurfaceReadout,
    TriangleSurfaceRenderer,
    align_endpoint_return,
    apply_foreground_ray_stabilization,
    apply_visible_surface_finish,
    build_bullet_time_condition,
    build_multiview_bullet_time_condition,
    composite_visible_surface,
    resolve_physical_shift_poses,
    run_bullet_time_rollout,
    visible_surface_enabled,
)
from .discrete import DiscreteQueryResult, SpatialWorldR1DiscreteWorld
from .generation import generate_trajectory_video, generate_video, load_memory_generator

__all__ = [
    "ADAPTER_SLOTS",
    "BulletTimeCondition",
    "DiscreteQueryResult",
    "EXPECTED_SHA256",
    "REPO_ROOT",
    "VENDOR_DIR",
    "ObservedSurfaceReadout",
    "ReleasePaths",
    "SpatialWorldR1DiscreteWorld",
    "SpatialWorldR1GeometryBackbone",
    "TriangleSurfaceRenderer",
    "align_endpoint_return",
    "apply_foreground_ray_stabilization",
    "apply_visible_surface_finish",
    "build_bullet_time_condition",
    "build_multiview_bullet_time_condition",
    "composite_visible_surface",
    "generate_trajectory_video",
    "generate_video",
    "generation_route",
    "load_geometry_slot",
    "load_memory_generator",
    "resolve_physical_shift_poses",
    "resolve_release_paths",
    "run_bullet_time_rollout",
    "understanding_route",
    "visible_surface_enabled",
]
