"""Standalone camera, projection, sun/sky, and GPU handle helpers for DennGL."""
from __future__ import annotations

import math
import numpy as np

from . import gpu as _gpu
from ._frame import QZ, to_quick

_LIGHT = np.array([-0.5, -0.6, 0.85], dtype=float)
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)


def hex_rgb(s: str) -> tuple[float, float, float]:
    h = str(s or "#888888").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (0.533, 0.533, 0.533)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return (0.533, 0.533, 0.533)


def _mix_hex(a: str, b: str, t: float) -> str:
    ra, ga, ba = hex_rgb(a)
    rb, gb, bb = hex_rgb(b)
    r = max(0, min(255, int(round((ra + (rb - ra) * t) * 255))))
    g = max(0, min(255, int(round((ga + (gb - ga) * t) * 255))))
    bl = max(0, min(255, int(round((ba + (bb - ba) * t) * 255))))
    return f"#{r:02x}{g:02x}{bl:02x}"


def _camera_matrix(az: float, el: float) -> np.ndarray:
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
    return rx @ rz


def _sun_from_hour(hour: float) -> np.ndarray:
    ang = (float(hour) % 24.0 - 6.0) / 12.0 * math.pi
    alt = max(0.08, math.sin(ang))
    vec = np.array([math.cos(ang), -0.35, alt * 1.4], dtype=float)
    nrm = float(np.linalg.norm(vec)) or 1.0
    return vec / nrm


def sun_params(hour: float | None = None, sky: str | None = None) -> dict:
    """Toward-the-sun direction in DennGL Y-up world space plus sky colours."""
    vec = _LIGHT if hour is None else _sun_from_hour(hour)
    d = to_quick(vec)
    elev = math.degrees(math.asin(max(-1.0, min(1.0, d[1]))))
    azim = math.degrees(math.atan2(d[0], d[2]))
    look = {
        "sunDir": d, "sunElev": elev, "sunAzim": azim,
        "skyTop": "#3a7ec4", "skyHorizon": "#c5def3", "groundHorizon": "#c3cab9",
        "groundBottom": "#8e977f", "sunBright": 1.65, "probe": 1.08, "night": False,
        "fillBright": 0.85, "fillColor": "#c8daf0", "sunAmbient": "#2c3846",
    }
    if sky == "dusk":
        look.update(
            skyTop="#2a1d3a", skyHorizon="#d9825a", sunBright=1.05, probe=0.6,
            fillBright=0.35, fillColor="#c99570", sunAmbient="#1a1014",
        )
    elif sky == "night":
        look.update(
            skyTop="#05080f", skyHorizon="#1b2638", sunBright=0.25, probe=0.18,
            night=True, fillBright=0.12, fillColor="#1a2740", sunAmbient="#07090e",
        )
    elif sky == "day":
        look.update(skyTop="#4a8fd0", skyHorizon="#d4e8f7")
    if sky == "night":
        look["fogColor"] = look["skyHorizon"]
    else:
        look["fogColor"] = _mix_hex(look["skyHorizon"], "#aebba4", 0.22)
    look["groundBottom"] = _mix_hex(look["fogColor"], "#4d5a3c", 0.6)
    return look


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, np.float64)
    f = np.asarray(target, np.float64) - eye
    f /= (np.linalg.norm(f) or 1.0)
    s = np.cross(f, np.asarray(up, np.float64))
    s /= (np.linalg.norm(s) or 1.0)
    u = np.cross(s, f)
    m = np.identity(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -s @ eye, -u @ eye, f @ eye
    return m


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    t = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = t / max(1e-6, aspect)
    m[1, 1] = t
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def orthographic(hw: float, hh: float, near: float, far: float) -> np.ndarray:
    m = np.zeros((4, 4))
    m[0, 0] = 1.0 / max(1e-6, hw)
    m[1, 1] = 1.0 / max(1e-6, hh)
    m[2, 2] = -2.0 / max(1e-6, far - near)
    m[2, 3] = -(far + near) / max(1e-6, far - near)
    m[3, 3] = 1.0
    return m


def camera_params(cam: dict, w: int, h: int) -> dict:
    """Orbit camera dict -> Y-up world eye/target/up/fov/near/far."""
    if "eye" in cam and "target" in cam:
        return {
            "eye": tuple(float(x) for x in cam["eye"]),
            "target": tuple(float(x) for x in cam["target"]),
            "up": tuple(float(x) for x in cam.get("up", (0.0, 1.0, 0.0))),
            "fov": float(cam.get("fov", 45.0)),
            "ortho": (cam.get("proj") or "persp") == "ortho",
            "mag": float(cam.get("scale", 1.0)),
            "near": float(cam.get("near", 2.0)),
            "far": float(cam.get("far", 40000.0)),
        }
    R = _camera_matrix(float(cam.get("az", 0.7)), float(cam.get("el", 0.35)))
    center = np.asarray(cam.get("center", (0.0, 0.0, 0.0)), float)
    right = R.T @ np.array([1.0, 0.0, 0.0])
    fwd = R.T @ np.array([0.0, 1.0, 0.0])
    up = R.T @ np.array([0.0, 0.0, 1.0])
    fovm = max(0.35, min(3.0, float(cam.get("fov", 1.0) or 1.0)))
    dist = float(cam.get("dist", 1000.0)) * fovm
    scale = max(1e-6, float(cam.get("scale", 1.0)))
    focal = scale * dist
    shift = -QZ * -right * (float(cam.get("panx", 0.0)) / scale) + up * (float(cam.get("pany", 0.0)) / scale)
    target = center + shift
    eye = target - fwd * dist
    vfov = math.degrees(2.0 * math.atan((max(2.0, h) / 2.0) / max(1e-6, focal)))
    ortho = (cam.get("proj") or "persp") == "ortho"
    if ortho:
        eye = target - fwd * max(dist, 4000.0)
    return {
        "eye": to_quick(eye),
        "target": to_quick(target),
        "up": (0.0, 1.0, 0.0),
        "fov": max(1.0, min(75.0, vfov)),
        "ortho": ortho,
        "mag": scale,
        "near": max(1.0, dist * 0.01),
        "far": dist * 40.0 + 20000.0,
    }


def camera_matrices(cam: dict, w: int, h: int, aspect: float | None = None):
    w, h = max(1, int(w)), max(1, int(h))
    cp = camera_params(cam, w, h)
    view = look_at(cp["eye"], cp["target"], cp["up"])
    a = float(aspect) if aspect else w / float(h)
    if cp["ortho"]:
        mag = max(1e-6, float(cp["mag"]))
        hh = (h / 2.0) / mag
        proj = orthographic(hh * a, hh, cp["near"], cp["far"] + 8000.0)
    else:
        proj = perspective(cp["fov"], a, cp["near"], cp["far"])
    return view, proj, cp


def gl_mat(m: np.ndarray) -> np.ndarray:
    """Row-major 4x4 -> column-major float32 contiguous array for OpenGL uniforms."""
    return np.ascontiguousarray(np.asarray(m, np.float32).T)


class GpuHandle:
    """Handle passed to every DennGL RenderPass during setup()."""

    def __init__(self, view):
        self.view = view

    @property
    def ctx(self):
        return self.view._ctx

    @property
    def scene(self):
        return self.view._gpu_scene

    @property
    def tier(self):
        return self.view._tier

    @property
    def settings(self):
        return _gpu.settings(self.view._tier)
