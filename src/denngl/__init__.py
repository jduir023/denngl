"""DennGL by Denntech LLC — OpenGL 3.3+ physically based 3D renderer for Python."""
from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Denntech LLC"
__license__ = "MIT"

from . import gpu, materials, passes, render_api, scene
from ._paths import assets_dir, cache_dir, hdri_dir, pbr_dir, shaders_dir, veg_dir
from .passes.tiers import Tier, tier as get_tier
from .renderer import (
    Renderer,
    build_demo_scene,
    create_standalone_context,
    list_tiers,
    probe_gpu,
    render_to_array,
    render_to_png,
)
from .types import Camera, Material, MaterialSpec, Mesh, MeshSpec, ScatterSpec, Scene, SunSky

__all__ = [
    "__version__",
    "__author__",
    "__license__",
    "Camera",
    "Material",
    "MaterialSpec",
    "Mesh",
    "MeshSpec",
    "Renderer",
    "ScatterSpec",
    "Scene",
    "SunSky",
    "Tier",
    "assets_dir",
    "build_demo_scene",
    "cache_dir",
    "create_standalone_context",
    "get_tier",
    "gpu",
    "hdri_dir",
    "list_tiers",
    "materials",
    "passes",
    "pbr_dir",
    "probe_gpu",
    "render_api",
    "render_to_array",
    "render_to_png",
    "scene",
    "shaders_dir",
    "veg_dir",
]
