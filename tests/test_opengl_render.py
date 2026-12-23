"""Real OpenGL 3.3 standalone rendering and GLSL shader compilation tests."""
from __future__ import annotations

import numpy as np
from PIL import Image

import denngl
from denngl import Camera, Renderer, SunSky, build_demo_scene, create_standalone_context, probe_gpu


def test_standalone_opengl_context_and_gpu_probe():
    ctx = create_standalone_context()
    try:
        info = probe_gpu(ctx)
        assert info.get("renderer"), "Expected non-empty OpenGL renderer string"
        assert info.get("version"), "Expected non-empty OpenGL version string"
        assert info.get("detected_tier") in ("low", "medium", "high", "ultra")
    finally:
        ctx.release()


def test_all_core_shaders_compile_cleanly():
    from denngl.passes import PROGRAMS
    from denngl.passes.frame_view import shader_source
    ctx = create_standalone_context()
    try:
        compiled = 0
        for name, (vs, fs) in PROGRAMS.items():
            prog = ctx.program(
                vertex_shader=shader_source(vs),
                fragment_shader=shader_source(fs),
            )
            assert prog is not None, f"Failed to compile shader program {name}"
            prog.release()
            compiled += 1
        assert compiled == len(PROGRAMS) and compiled >= 15
    finally:
        ctx.release()


def test_full_frame_render_to_array_and_png(tmp_path):
    scene = build_demo_scene()
    cam = Camera(eye=(320.0, 150.0, 340.0), target=(0.0, 64.0, 0.0), fov=40.0)
    sun = SunSky(hour=10.5, sky="day")

    with Renderer(width=320, height=180, tier="high") as r:
        rgba = r.render(scene=scene, camera=cam, sun_sky=sun, frames=2)
        assert rgba.shape == (180, 320, 4)
        assert rgba.dtype == np.uint8
        # Verify non-blank, multi-color shaded output
        rgb = rgba[..., :3]
        assert float(rgb.mean()) > 10.0, "Rendered image is too dark / blank"
        assert float(rgb.std()) > 10.0, "Rendered image lacks color/shading variance"
        unique_colors = len(np.unique(rgb.reshape(-1, 3), axis=0))
        assert unique_colors > 500, f"Expected rich shaded output, got only {unique_colors} unique RGB colors"

        out_png = tmp_path / "test_render.png"
        r.render_to_png(out_png, scene=scene, camera=cam, sun_sky=sun, frames=1)
        assert out_png.is_file() and out_png.stat().st_size > 5000
        with Image.open(out_png) as im:
            assert im.size == (320, 180)
