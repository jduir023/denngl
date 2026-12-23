"""Package-relative resource and cache path helpers for DennGL."""
from __future__ import annotations

import os
import sys
import tempfile
from importlib import resources
from pathlib import Path


def package_root() -> Path:
    """Return the filesystem path to the installed denngl package directory."""
    try:
        trav = resources.files("denngl")
        p = Path(str(trav))
        if p.is_dir():
            return p
    except Exception:
        pass
    return Path(__file__).resolve().parent


def shaders_dir() -> Path:
    """Return the bundled GLSL shaders directory."""
    return package_root() / "shaders"


def assets_dir() -> Path:
    """Return the bundled CC0 assets directory."""
    return package_root() / "assets"


def pbr_dir() -> Path:
    return assets_dir() / "pbr"


def pbr_detail_dir() -> Path:
    return assets_dir() / "pbr_detail"


def hdri_dir() -> Path:
    return assets_dir() / "hdri"


def veg_dir() -> Path:
    return assets_dir() / "veg"


def cache_dir() -> Path:
    """Writable per-user cache directory for DennGL (override with DENNGL_CACHE_DIR)."""
    env = os.environ.get("DENNGL_CACHE_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
        return Path(base) / "Denntech" / "DennGL" / "cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "denngl"
    return Path.home() / ".cache" / "denngl"
