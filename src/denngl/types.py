"""Core renderer-neutral data types and ergonomic scene builders for DennGL."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import numpy as np

from ._frame import FLIP_WINDING, QZ

STRIDE_F = 14  # pos(3), nrm(3), uv(2), tangent(3), binormal(3)


@dataclass
class MaterialSpec:
    """PBR material definition consumed by DennGL passes."""

    key: str
    base: str = "#888888"
    roughness: float = 0.8
    metalness: float = 0.0
    opacity: float = 1.0
    albedo: str | None = None
    normal: str | None = None
    normal_strength: float = 1.0
    tile: tuple[float, float] = (48.0, 48.0)
    blend: bool = False
    specular: float = 0.5
    clearcoat: float = 0.0
    roughness_map: str | None = None
    transmission: float = 0.0
    ior: float = 1.5
    thickness: float = 0.0
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ao_map: str | None = None
    height_map: str | None = None
    pbr_set: str | None = None
    grass: bool = False

    def to_map(self) -> dict:
        er, eg, eb = self.emissive
        return {
            "key": self.key, "base": self.base, "roughness": self.roughness,
            "metalness": self.metalness, "opacity": self.opacity,
            "albedo": self.albedo or "", "normal": self.normal or "",
            "roughnessMap": self.roughness_map or "",
            "normalStrength": self.normal_strength, "blend": self.blend,
            "specular": self.specular, "clearcoat": self.clearcoat,
            "transmission": self.transmission, "ior": self.ior,
            "thickness": self.thickness,
            "emissiveR": er, "emissiveG": eg, "emissiveB": eb,
        }


Material = MaterialSpec


@dataclass
class MeshSpec:
    """Indexed triangle mesh in DennGL Y-up world space (14 floats per vertex)."""

    uid: int
    part: str
    material: str
    verts: np.ndarray
    index: np.ndarray
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]
    faces: int = 0
    names: set[str] = field(default_factory=set)
    pick_only: bool = False

    @property
    def triangles(self) -> int:
        return int(len(self.index) // 3)


@dataclass
class ScatterSpec:
    """Instanced scatter description (e.g. grass blades) in plan-space inches."""

    kind: str = "grass"
    ground_poly: tuple = ()
    exclude_polys: tuple = ()
    z: float = 0.0
    density_per_ft2: float = 0.0
    seed: int = 0
    params: dict = field(default_factory=dict)


@dataclass
class Camera:
    """Camera configuration supporting either look-at (eye/target) or orbit parameters."""

    eye: tuple[float, float, float] | None = None
    target: tuple[float, float, float] = (0.0, 48.0, 0.0)
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    fov: float = 42.0
    near: float = 2.0
    far: float = 40000.0
    ortho: bool = False
    az: float = 0.72
    el: float = 0.28
    dist: float = 480.0

    def to_dict(self) -> dict:
        if self.eye is not None:
            return {
                "eye": self.eye,
                "target": self.target,
                "up": self.up,
                "fov": self.fov,
                "near": self.near,
                "far": self.far,
                "proj": "ortho" if self.ortho else "persp",
            }
        return {
            "az": self.az,
            "el": self.el,
            "center": self.target,
            "dist": self.dist,
            "scale": 1.0,
            "panx": 0.0,
            "pany": 0.0,
            "fov": 1.0,
            "proj": "ortho" if self.ortho else "persp",
        }


@dataclass
class SunSky:
    """Sun position and sky mood preset ('', 'day', 'dusk', 'night')."""

    hour: float | None = 10.5
    sky: str = "day"


def _plan_verts_to_world(verts: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, np.float32).copy()
    for a in (0, 3, 8, 11):
        x, y, z = v[:, a].copy(), v[:, a + 1].copy(), v[:, a + 2].copy()
        v[:, a], v[:, a + 1], v[:, a + 2] = x, z, QZ * y
    return v


def _quad_plan(p0, p1, p3, tile=(48.0, 48.0)):
    p0, p1, p3 = (np.asarray(x, "f8") for x in (p0, p1, p3))
    u, v = p1 - p0, p3 - p0
    n = np.cross(u, v)
    n /= (np.linalg.norm(n) or 1.0)
    lu, lv = float(np.linalg.norm(u)) or 1.0, float(np.linalg.norm(v)) or 1.0
    t, b = u / lu, v / lv
    pts = [p0, p1, p1 + v, p3]
    uvs = [(0.0, 0.0), (lu / tile[0], 0.0), (lu / tile[0], lv / tile[1]), (0.0, lv / tile[1])]
    verts = np.array([[*p, *n, *uv, *t, *b] for p, uv in zip(pts, uvs)], "f4")
    idx = np.array([0, 2, 1, 0, 3, 2] if FLIP_WINDING else [0, 1, 2, 0, 2, 3], "u4")
    return verts, idx


def _tri_plan(p0, p1, p2, tile=(48.0, 48.0)):
    p0, p1, p2 = (np.asarray(x, "f8") for x in (p0, p1, p2))
    u = p1 - p0
    n = np.cross(u, p2 - p0)
    n /= (np.linalg.norm(n) or 1.0)
    t = u / (np.linalg.norm(u) or 1.0)
    b = np.cross(n, t)
    uv = lambda p: (float(np.dot(p - p0, t)) / tile[0], float(np.dot(p - p0, b)) / tile[1])
    verts = np.array([[*p, *n, *uv(p), *t, *b] for p in (p0, p1, p2)], "f4")
    idx = np.array([0, 2, 1] if FLIP_WINDING else [0, 1, 2], "u4")
    return verts, idx


def _merge_parts(parts):
    vs, ids, off = [], [], 0
    for v, i in parts:
        vs.append(v)
        ids.append(i + off)
        off += len(v)
    return np.concatenate(vs, axis=0), np.concatenate(ids, axis=0)


class Mesh:
    """Ergonomic mesh constructors producing DennGL MeshSpec objects."""

    @staticmethod
    def from_arrays(
        positions: np.ndarray,
        indices: np.ndarray,
        material: str,
        *,
        normals: np.ndarray | None = None,
        uvs: np.ndarray | None = None,
        part: str = "",
        uid: int = 0,
        world_space: bool = True,
    ) -> MeshSpec:
        pos = np.asarray(positions, np.float32).reshape(-1, 3)
        idx = np.asarray(indices, np.uint32).reshape(-1)
        n = len(pos)
        if normals is None:
            nrm = np.zeros((n, 3), np.float32)
            tris = idx.reshape(-1, 3)
            e1 = pos[tris[:, 1]] - pos[tris[:, 0]]
            e2 = pos[tris[:, 2]] - pos[tris[:, 0]]
            fn = np.cross(e1, e2)
            for c in range(3):
                np.add.at(nrm, tris[:, c], fn)
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.divide(nrm, np.where(ln > 1e-6, ln, 1.0))
        else:
            nrm = np.asarray(normals, np.float32).reshape(n, 3)
        uv = np.zeros((n, 2), np.float32) if uvs is None else np.asarray(uvs, np.float32).reshape(n, 2)
        up_ref = np.where(
            np.abs(nrm[:, 1:2]) < 0.95,
            np.array([0.0, 1.0, 0.0], np.float32),
            np.array([1.0, 0.0, 0.0], np.float32),
        )
        tan = np.cross(up_ref, nrm)
        tln = np.linalg.norm(tan, axis=1, keepdims=True)
        tan = np.divide(tan, np.where(tln > 1e-6, tln, 1.0))
        binrm = np.cross(nrm, tan)
        verts = np.concatenate([pos, nrm, uv, tan, binrm], axis=1).astype(np.float32)
        if not world_space:
            verts = _plan_verts_to_world(verts)
        bmin = tuple(float(x) for x in verts[:, :3].min(axis=0))
        bmax = tuple(float(x) for x in verts[:, :3].max(axis=0))
        return MeshSpec(uid=uid, part=part or material, material=material, verts=verts, index=idx, bmin=bmin, bmax=bmax)

    @staticmethod
    def quad(p0, p1, p3, material: str, *, tile=(48.0, 48.0), part: str = "", uid: int = 0) -> MeshSpec:
        v, i = _quad_plan(p0, p1, p3, tile=tile)
        v = _plan_verts_to_world(v)
        return MeshSpec(
            uid=uid, part=part or material, material=material, verts=v, index=i,
            bmin=tuple(float(x) for x in v[:, :3].min(axis=0)),
            bmax=tuple(float(x) for x in v[:, :3].max(axis=0)),
        )

    @staticmethod
    def box(lo, hi, material: str, *, tile=(48.0, 48.0), skip: Iterable[str] = (), part: str = "", uid: int = 0) -> MeshSpec:
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        faces = {
            "-y": ((x0, y0, z0), (x1, y0, z0), (x0, y0, z1)),
            "+y": ((x1, y1, z0), (x0, y1, z0), (x1, y1, z1)),
            "-x": ((x0, y1, z0), (x0, y0, z0), (x0, y1, z1)),
            "+x": ((x1, y0, z0), (x1, y1, z0), (x1, y0, z1)),
            "+z": ((x0, y0, z1), (x1, y0, z1), (x0, y1, z1)),
            "-z": ((x0, y1, z0), (x1, y1, z0), (x0, y0, z0)),
        }
        skip_s = set(skip)
        parts = [_quad_plan(*f, tile=tile) for k, f in faces.items() if k not in skip_s]
        v, i = _merge_parts(parts)
        v = _plan_verts_to_world(v)
        return MeshSpec(
            uid=uid, part=part or material, material=material, verts=v, index=i,
            bmin=tuple(float(x) for x in v[:, :3].min(axis=0)),
            bmax=tuple(float(x) for x in v[:, :3].max(axis=0)),
        )

    @staticmethod
    def gable_roof(
        x0: float, y0: float, x1: float, y1: float, eave_z: float, ridge_z: float,
        material: str, *, overhang: float = 12.0, tile=(36.0, 30.0), part: str = "roof", uid: int = 0
    ) -> MeshSpec:
        ym = 0.5 * (y0 + y1)
        ox0, ox1 = x0 - overhang, x1 + overhang
        oy0, oy1 = y0 - overhang, y1 + overhang
        drop = overhang * (ridge_z - eave_z) / max(1e-3, 0.5 * (y1 - y0))
        ez = eave_z - drop
        parts = [
            _quad_plan((ox0, oy0, ez), (ox1, oy0, ez), (ox0, ym, ridge_z), tile=tile),
            _quad_plan((ox1, oy1, ez), (ox0, oy1, ez), (ox1, ym, ridge_z), tile=tile),
        ]
        v, i = _merge_parts(parts)
        v = _plan_verts_to_world(v)
        return MeshSpec(
            uid=uid, part=part, material=material, verts=v, index=i,
            bmin=tuple(float(x) for x in v[:, :3].min(axis=0)),
            bmax=tuple(float(x) for x in v[:, :3].max(axis=0)),
        )

    @staticmethod
    def gable_ends(
        x0: float, y0: float, x1: float, y1: float, eave_z: float, ridge_z: float,
        material: str, *, tile=(48.0, 48.0), part: str = "gable", uid: int = 0
    ) -> MeshSpec:
        ym = 0.5 * (y0 + y1)
        parts = [
            _tri_plan((x0, y1, eave_z), (x0, y0, eave_z), (x0, ym, ridge_z), tile=tile),
            _tri_plan((x1, y0, eave_z), (x1, y1, eave_z), (x1, ym, ridge_z), tile=tile),
        ]
        v, i = _merge_parts(parts)
        v = _plan_verts_to_world(v)
        return MeshSpec(
            uid=uid, part=part, material=material, verts=v, index=i,
            bmin=tuple(float(x) for x in v[:, :3].min(axis=0)),
            bmax=tuple(float(x) for x in v[:, :3].max(axis=0)),
        )


@dataclass
class Scene:
    """Complete 3D scene container for DennGL."""

    meshes: list[MeshSpec] = field(default_factory=list)
    materials: dict[str, MaterialSpec] = field(default_factory=dict)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 240.0
    faces_in: int = 0
    faces_drawn: int = 0
    ground: dict | None = None
    scatter: list[ScatterSpec] = field(default_factory=list)
    plants: list = field(default_factory=list)
    site_hints: dict = field(default_factory=dict)
    front_hint: tuple | None = None

    def add_material(self, material: MaterialSpec) -> MaterialSpec:
        self.materials[material.key] = material
        return material

    def add_mesh(self, mesh: MeshSpec, material: MaterialSpec | None = None) -> MeshSpec:
        if mesh.uid == 0 and self.meshes:
            mesh.uid = len(self.meshes)
        if material is not None:
            self.materials[material.key] = material
        self.meshes.append(mesh)
        self._recompute_bounds()
        return mesh

    def _recompute_bounds(self) -> None:
        if not self.meshes:
            return
        bmins = np.array([m.bmin for m in self.meshes], dtype=float)
        bmaxs = np.array([m.bmax for m in self.meshes], dtype=float)
        lo = bmins.min(axis=0)
        hi = bmaxs.max(axis=0)
        c = 0.5 * (lo + hi)
        self.center = (float(c[0]), float(c[1]), float(c[2]))
        self.radius = max(12.0, float(np.linalg.norm(hi - lo) * 0.5))

    @property
    def triangles(self) -> int:
        return sum(m.triangles for m in self.meshes)
