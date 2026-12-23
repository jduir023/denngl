# DennGL by Denntech LLC

**DennGL** is an open-source **OpenGL 3.3+ physically based (PBR) 3D renderer** for Python, built on [ModernGL](https://github.com/moderngl/moderngl) and originally developed by [Denntech LLC](https://denntech.io) for DennCad.

DennGL is released under the **MIT License** with bundled **CC0 (public domain)** PBR texture sets, HDRIs, and vegetation atlases — free for commercial, closed-source, and open-source projects alike.

---

## Features

- **Cook-Torrance GGX PBR Pipeline:** Metallic/roughness workflow with normal mapping, AO, clearcoat, thin-glass transmission/Fresnel, and emissive support.
- **Procedural & CC0 Material Library:** Built-in procedural architectural materials (brick, stone, lap siding, shingles, metal roofing, wood framing, concrete) plus curated CC0 PBR textures and HDRIs (see [ASSETS.md](ASSETS.md)).
- **Sky, Sun & Shadows:** Physical sky dome + prefiltered IBL environment baking, 2–4 cascade shadow maps (CSM), screen-space contact shadows, atmospheric fog, and distant horizon silhouettes.
- **Post-Processing & Quality Tiers:** SSAO/GTAO, screen-space reflections (SSR), HDR temporal anti-aliasing (TAA) & FXAA, auto-exposure, ACES filmic tonemapping, architectural edge outlines, and automatic GPU tier detection (`low`, `medium`, `high`, `ultra`).
- **Headless & Interactive:** Zero-Qt core renders straight to NumPy arrays or PNGs via `moderngl.create_standalone_context()`; optional `denngl[qt]` extra provides an interactive `QOpenGLWidget` wrapper.

---

## Installation

```bash
pip install denngl
```

With optional Qt6 interactive viewport support:

```bash
pip install "denngl[qt]"
```

### Requirements
- Python **3.10+**
- OpenGL **3.3 Core Profile** (or newer) GPU / driver

---

## Quickstart

```python
from denngl import Camera, Material, Mesh, Scene, SunSky, render_to_png

FT = 12.0  # scene units are inches (Z-up plan helpers convert to Y-up world space)

scene = Scene()
scene.add_material(Material(key="grass", base="#5a6b44", roughness=0.92, tile=(96.0, 96.0), grass=True))
scene.add_material(Material(key="brick_red", base="#9e4738", roughness=0.82, tile=(36.0, 36.0)))
scene.add_material(Material(key="metal_roof", base="#3e4b59", roughness=0.35, metalness=0.75, tile=(48.0, 48.0)))

scene.add_mesh(Mesh.quad((-120 * FT, -120 * FT, 0), (120 * FT, -120 * FT, 0), (-120 * FT, 120 * FT, 0), "grass", tile=(96.0, 96.0)))
scene.add_mesh(Mesh.box((-12 * FT, -8 * FT, 0), (12 * FT, 8 * FT, 9 * FT), "brick_red", skip=("-z", "+z")))
scene.add_mesh(Mesh.gable_roof(-12 * FT, -8 * FT, 12 * FT, 8 * FT, eave_z=9 * FT, ridge_z=14 * FT, material="metal_roof"))

render_to_png(
    scene,
    "render.png",
    width=1280,
    height=720,
    camera=Camera(eye=(26 * FT, 13 * FT, 26 * FT), target=(0.0, 6 * FT, 0.0), fov=40.0),
    sun_sky=SunSky(hour=10.5, sky="day"),
    tier="high",
)
```

You can also render the built-in architectural demo scene directly:

```bash
python examples/render_demo.py --out demo.png
```

---

## License

- **Code & GLSL Shaders:** [MIT License](LICENSE) — Copyright (c) 2026 Denntech LLC.
- **Bundled Textures, HDRIs & Vegetation Atlases:** **CC0 1.0 Universal** (Public Domain) — full provenance and SHA-256 hashes in [ASSETS.md](ASSETS.md).

Built by **[Denntech LLC](https://denntech.io)**.
