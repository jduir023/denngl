"""High-level standalone OpenGL 3.3+ renderer API for DennGL."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from . import gpu as _gpu
from .passes import tiers as _tiers
from .passes._headless import HeadlessRenderer
from .passes._mgl import moderngl
from .types import Camera, MaterialSpec, MeshSpec, Scene, SunSky


def create_standalone_context(require: int = 330):
    """Create a headless OpenGL 3.3+ ModernGL context (no window required)."""
    return moderngl.create_standalone_context(require=require)


def probe_gpu(ctx=None) -> dict:
    """Probe the OpenGL context and return vendor, renderer, version, and detected tier."""
    owned = ctx is None
    if owned:
        ctx = create_standalone_context()
    try:
        info = _gpu.probe(ctx)
        info["detected_tier"] = _gpu.detect_tier(info)
        return info
    finally:
        if owned:
            ctx.release()


def list_tiers() -> tuple[str, ...]:
    """Return supported quality tier names."""
    return tuple(_tiers.TIER_NAMES)


def build_demo_scene() -> Scene:
    """Build DennGL's built-in architectural PBR demo scene."""
    from .passes import demo_scene
    d = demo_scene.build()
    meshes: list[MeshSpec] = []
    mats: dict[str, MaterialSpec] = {}
    valid_fields = set(MaterialSpec.__dataclass_fields__.keys())
    for group in ("opaque", "glass"):
        for key, (spec, v, i) in d[group].items():
            k = len(meshes)
            meshes.append(MeshSpec(
                uid=k, part=key, material=key, verts=v, index=i,
                bmin=tuple(float(x) for x in v[:, :3].min(axis=0)),
                bmax=tuple(float(x) for x in v[:, :3].max(axis=0)),
            ))
            extra = {"transmission": 0.9, "blend": True} if group == "glass" else {}
            filtered = {fk: fv for fk, fv in {**spec, **extra}.items() if fk in valid_fields}
            mats[key] = MaterialSpec(**filtered)
    return Scene(
        meshes=meshes,
        materials=mats,
        center=tuple(float(x) for x in d["center"]),
        radius=float(d["radius"]),
        scatter=[d["grass"]],
    )


class Renderer:
    """Standalone OpenGL 3.3+ PBR renderer backed by DennGL's multi-pass pipeline."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        *,
        tier: str = "high",
        ctx=None,
        edges: bool | None = None,
        style: str = "shaded",
    ):
        self._owns_ctx = ctx is None
        self.ctx = create_standalone_context() if ctx is None else ctx
        self._driver = HeadlessRenderer(self.ctx, width, height, tier=tier, edges=edges, style=style)
        self.gpu_info = _gpu.probe(self.ctx)

    @property
    def width(self) -> int:
        return self._driver.w

    @property
    def height(self) -> int:
        return self._driver.h

    @property
    def tier(self) -> str:
        return self._driver.tier.name

    @property
    def passes(self) -> list:
        return self._driver.passes

    @property
    def pass_ms(self) -> dict[str, float]:
        return dict(self._driver.pass_ms)

    def set_tier(self, tier: str) -> None:
        self._driver.set_tier(tier)

    def set_style(self, style: str) -> None:
        self._driver.set_style(style)

    def resize(self, width: int, height: int) -> None:
        self._driver.resize(width, height)

    def load_scene(self, scene: Scene):
        return self._driver.load_scene(scene)

    def render(
        self,
        scene: Scene | None = None,
        camera: Camera | dict | None = None,
        sun_sky: SunSky | None = None,
        *,
        stage: str = "furnished",
        frames: int = 1,
    ) -> np.ndarray:
        """Render the scene and return an RGBA8 numpy array of shape (H, W, 4)."""
        if scene is not None:
            self.load_scene(scene)
        elif self._driver.scene is None:
            self.load_scene(build_demo_scene())

        sun = sun_sky or SunSky()
        cam_obj = camera if isinstance(camera, Camera) else None
        cam_dict = camera if isinstance(camera, dict) else (cam_obj.to_dict() if cam_obj else None)

        if cam_dict is not None and "eye" in cam_dict and "target" in cam_dict:
            eye = cam_dict["eye"]
            target = cam_dict["target"]
            fov = float(cam_dict.get("fov", 42.0))
        else:
            sc = self._driver.scene
            c = getattr(sc, "center", (0.0, 48.0, 0.0))
            r = max(60.0, float(getattr(sc, "radius", 240.0)))
            az = float((cam_dict or {}).get("az", 0.72))
            el = float((cam_dict or {}).get("el", 0.28))
            dist = float((cam_dict or {}).get("dist", r * 1.9))
            eye = (
                c[0] + dist * math.cos(el) * math.sin(az),
                c[1] + dist * math.sin(el) + 18.0,
                c[2] + dist * math.cos(el) * math.cos(az),
            )
            target = c
            fov = 42.0

        cam_payload = {
            "eye": eye,
            "target": target,
            "up": (0.0, 1.0, 0.0),
            "fov": fov,
            "near": float((cam_dict or {}).get("near", 2.0)),
            "far": float((cam_dict or {}).get("far", 40000.0)),
            "proj": (cam_dict or {}).get("proj", "persp"),
        }
        hour_val = 10.5 if sun.hour is None else float(sun.hour)
        for fi in range(max(1, int(frames))):
            frame = self._driver.make_frame(
                cam=cam_payload,
                hour=hour_val,
                sky=sun.sky,
                t=fi * (1.0 / 60.0),
                stage=stage,
            )
            self._driver.render(frame)
        data = self._driver.screen.read(components=4)
        rgba = np.frombuffer(data, np.uint8).reshape(self.height, self.width, 4)[::-1].copy()
        return rgba

    def render_to_png(
        self,
        path: str | Path,
        scene: Scene | None = None,
        camera: Camera | dict | None = None,
        sun_sky: SunSky | None = None,
        *,
        stage: str = "furnished",
        frames: int = 2,
    ) -> Path:
        """Render the scene and save as a PNG file."""
        from PIL import Image
        rgba = self.render(scene=scene, camera=camera, sun_sky=sun_sky, stage=stage, frames=frames)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba, mode="RGBA").save(out_path)
        return out_path

    def release(self) -> None:
        self._driver.release()
        if self._owns_ctx and self.ctx is not None:
            self.ctx.release()
            self.ctx = None

    def __enter__(self) -> "Renderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def render_to_array(
    scene: Scene,
    *,
    width: int = 1280,
    height: int = 720,
    camera: Camera | dict | None = None,
    sun_sky: SunSky | None = None,
    tier: str = "high",
    stage: str = "furnished",
    frames: int = 2,
) -> np.ndarray:
    """One-shot convenience helper: render scene to an (H, W, 4) uint8 RGBA array."""
    with Renderer(width=width, height=height, tier=tier) as r:
        return r.render(scene=scene, camera=camera, sun_sky=sun_sky, stage=stage, frames=frames)


def render_to_png(
    scene: Scene,
    path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    camera: Camera | dict | None = None,
    sun_sky: SunSky | None = None,
    tier: str = "high",
    stage: str = "furnished",
    frames: int = 2,
) -> Path:
    """One-shot convenience helper: render scene directly to a PNG file."""
    with Renderer(width=width, height=height, tier=tier) as r:
        return r.render_to_png(path, scene=scene, camera=camera, sun_sky=sun_sky, stage=stage, frames=frames)
