"""Unit tests for DennGL's public API, procedural materials, and quality tiers."""
from __future__ import annotations

import numpy as np

import denngl
from denngl import Camera, Material, Mesh, Scene, SunSky


def test_tiers_api():
    tiers = denngl.list_tiers()
    assert set(("low", "medium", "high", "ultra")).issubset(set(tiers))
    t = denngl.get_tier("high")
    assert t.name == "high"


def test_mesh_and_scene_builders():
    scene = Scene()
    mat = Material(key="brick_red", base="#9e4738", roughness=0.82)
    scene.add_material(mat)
    box = Mesh.box((-60, -48, 0), (60, 48, 96), "brick_red")
    roof = Mesh.gable_roof(-60, -48, 60, 48, 96, 144, "metal_roof")
    scene.add_mesh(box)
    scene.add_mesh(roof)
    assert len(scene.meshes) == 2
    assert scene.triangles > 0
    assert box.verts.shape[1] == 14
    assert scene.radius > 12.0


def test_material_resolution_and_procedural_maps():
    spec = Material(key="grass", base="#5a6b44", roughness=0.92, grass=True)
    resolved = denngl.materials.resolve(spec)
    assert isinstance(resolved, dict)
    assert "maps" in resolved and "albedo" in resolved["maps"]
    assert pathlib_exists(resolved["maps"]["albedo"])


def pathlib_exists(p: str) -> bool:
    from pathlib import Path
    return Path(p).is_file()


def test_camera_and_sun_sky():
    cam = Camera(eye=(300.0, 140.0, 300.0), target=(0.0, 48.0, 0.0), fov=42.0)
    d = cam.to_dict()
    assert d["eye"] == (300.0, 140.0, 300.0)
    sun = SunSky(hour=10.5, sky="day")
    assert sun.sky == "day"
