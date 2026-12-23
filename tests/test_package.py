"""Package metadata, bundled resource discovery, and proprietary-leak checks."""
from __future__ import annotations

import pathlib
import re

import denngl


def test_version_and_metadata():
    assert denngl.__version__ == "1.0.0"
    assert denngl.__author__ == "Denntech LLC"
    assert denngl.__license__ == "MIT"


def test_bundled_shaders_and_assets_exist():
    sh = denngl.shaders_dir()
    assert sh.is_dir()
    glsl_files = list(sh.rglob("*.glsl"))
    assert len(glsl_files) >= 60, f"Expected >=60 GLSL shaders, got {len(glsl_files)}"

    assets = denngl.assets_dir()
    assert assets.is_dir()
    assert (assets / "ASSETS.md").is_file()
    assert (assets / "pbr" / "manifest.json").is_file()
    assert len(list((assets / "hdri").glob("*.hdr"))) >= 1
    assert len(list((assets / "veg").glob("*.png"))) >= 1


def test_zero_proprietary_denncad_leaks():
    pkg_root = pathlib.Path(denngl.__file__).resolve().parent
    # Must NOT ship any .acad presets, manuals, or dev-only veg baker
    assert not (pkg_root / "assets" / "presets").exists()
    assert list(pkg_root.rglob("*.acad")) == []
    assert list(pkg_root.rglob("*.pdf")) == []
    assert not (pkg_root / "passes" / "veg_lib" / "bake.py").exists()

    # Must NOT import any DennCad-private modules
    forbidden = re.compile(
        r"^\s*(?:from|import)\s+(?:scene3d|viewer3d|viewer3d_denngl|edit3d|mainwindow|drawing_library|estimator|irc_code|quick_frame|pbr_materials|denngl_scene|denngl_passes)\b",
        re.M,
    )
    bad = []
    for pyf in pkg_root.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8", errors="replace")
        m = forbidden.search(txt)
        if m:
            bad.append(f"{pyf.relative_to(pkg_root)}: {m.group(0).strip()}")
    assert not bad, f"Found forbidden DennCad imports: {bad}"


def test_plugin_passes_loaded_cleanly():
    from denngl.passes import PLUGIN_STATUS, PASS_ORDER
    assert len(PASS_ORDER) >= 16
    errors = [r for r in PLUGIN_STATUS if r.get("error")]
    assert not errors, f"Plugin pass load errors: {errors}"
