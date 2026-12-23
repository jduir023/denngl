"""Self-contained DennGL architectural PBR demo rendering to PNG using OpenGL 3.3."""
from __future__ import annotations

import argparse
from pathlib import Path

from denngl import Camera, Material, Mesh, Renderer, ScatterSpec, Scene, SunSky

FT = 12.0  # 1 foot = 12 inches


def build_architectural_scene() -> Scene:
    """Build a small gabled cottage with brick wainscot, wood siding, metal roof, windows, and lawn."""
    scene = Scene()

    # Materials
    scene.add_material(Material(key="grass", base="#5a6b44", roughness=0.92, tile=(96.0, 96.0), grass=True))
    scene.add_material(Material(key="concrete", base="#b8b5ad", roughness=0.88, tile=(48.0, 48.0)))
    scene.add_material(Material(key="brick_wainscot", base="#9a4b3c", roughness=0.82, tile=(36.0, 36.0)))
    scene.add_material(Material(key="lumber_siding", base="#d8cbb8", roughness=0.72, tile=(48.0, 48.0)))
    scene.add_material(Material(key="metal_roof", base="#394652", roughness=0.35, metalness=0.72, tile=(48.0, 48.0)))
    scene.add_material(Material(key="trimpaint_white", base="#f0ede6", roughness=0.45, tile=(48.0, 48.0)))
    scene.add_material(Material(key="lumber_door", base="#6e4326", roughness=0.58, tile=(36.0, 36.0)))
    scene.add_material(Material(key="glass_window", base="#9bc2d8", roughness=0.06, transmission=0.9, blend=True, opacity=0.35))

    w, d = 24 * FT, 16 * FT
    x0, x1 = -w / 2, w / 2
    y0, y1 = -d / 2, d / 2
    wain_h = 3.2 * FT
    eave_h = 9.5 * FT
    ridge_h = 15.0 * FT

    # Ground lawn + concrete driveway/walkway
    scene.add_mesh(Mesh.quad((-140 * FT, -140 * FT, 0), (140 * FT, -140 * FT, 0), (-140 * FT, 140 * FT, 0), "grass", tile=(96.0, 96.0)))
    scene.add_mesh(Mesh.quad((-4 * FT, y1, 0.35), (4 * FT, y1, 0.35), (-4 * FT, y1 + 36 * FT, 0.35), "concrete", tile=(48.0, 48.0)))
    scene.add_mesh(Mesh.box((x0 - 0.5 * FT, y0 - 0.5 * FT, 0), (x1 + 0.5 * FT, y1 + 0.5 * FT, 0.8 * FT), "concrete", skip=("-z",)))

    # Brick wainscot + upper walls + gable ends
    scene.add_mesh(Mesh.box((x0, y0, 0.8 * FT), (x1, y1, wain_h), "brick_wainscot", skip=("-z", "+z"), tile=(36.0, 36.0)))
    scene.add_mesh(Mesh.box((x0, y0, wain_h), (x1, y1, eave_h), "lumber_siding", skip=("-z", "+z"), tile=(48.0, 48.0)))
    scene.add_mesh(Mesh.gable_ends(x0, y0, x1, y1, eave_h, ridge_h, "lumber_siding", tile=(48.0, 48.0)))

    # Standing-seam metal gable roof
    scene.add_mesh(Mesh.gable_roof(x0, y0, x1, y1, eave_h, ridge_h, "metal_roof", overhang=1.2 * FT, tile=(48.0, 48.0)))

    # Front door + trim + windows on +Y facade
    scene.add_mesh(Mesh.box((-1.8 * FT, y1, 0.8 * FT), (1.8 * FT, y1 + 2.0, 7.6 * FT), "lumber_door", skip=("-y", "-z")))
    for wx in (-7.0 * FT, 7.0 * FT):
        scene.add_mesh(Mesh.box((wx - 2.2 * FT, y1, 3.4 * FT), (wx + 2.2 * FT, y1 + 1.8, 7.2 * FT), "trimpaint_white", skip=("-y",)))
        scene.add_mesh(Mesh.quad((wx - 1.8 * FT, y1 + 2.0, 3.8 * FT), (wx + 1.8 * FT, y1 + 2.0, 3.8 * FT), (wx - 1.8 * FT, y1 + 2.0, 6.8 * FT), "glass_window"))

    # Instanced grass scatter around the building footprint
    pad = 50 * FT
    scene.scatter.append(ScatterSpec(
        kind="grass",
        ground_poly=((-pad, -pad), (pad, -pad), (pad, pad), (-pad, pad)),
        exclude_polys=(
            ((x0 - 1.5 * FT, y0 - 1.5 * FT), (x1 + 1.5 * FT, y0 - 1.5 * FT), (x1 + 1.5 * FT, y1 + 1.5 * FT), (x0 - 1.5 * FT, y1 + 1.5 * FT)),
            ((-4.2 * FT, y1), (4.2 * FT, y1), (4.2 * FT, y1 + 36 * FT), (-4.2 * FT, y1 + 36 * FT)),
        ),
        z=0.0,
        density_per_ft2=12.0,
        seed=42,
    ))
    return scene


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a DennGL PBR architectural demo to PNG.")
    ap.add_argument("--out", type=Path, default=Path("demo.png"), help="Output PNG path")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--tier", default="high", choices=("low", "medium", "high", "ultra"))
    args = ap.parse_args()

    scene = build_architectural_scene()
    cam = Camera(eye=(-28 * FT, 12 * FT, 30 * FT), target=(0.0, 6.5 * FT, 0.0), fov=38.0)
    sun = SunSky(hour=15.0, sky="")

    with Renderer(width=args.width, height=args.height, tier=args.tier) as r:
        out = r.render_to_png(args.out, scene=scene, camera=cam, sun_sky=sun, frames=8)
        print(f"Rendered {out} ({args.width}x{args.height}, tier={r.tier}, GPU={r.gpu_info.get('renderer')})")


if __name__ == "__main__":
    main()
