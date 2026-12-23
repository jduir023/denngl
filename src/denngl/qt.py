"""Optional PySide6 OpenGL widget wrapper for DennGL (pip install denngl[qt])."""
from __future__ import annotations

try:
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "denngl.qt requires PySide6. Install optional Qt support with: pip install denngl[qt]"
    ) from exc

from .passes._mgl import moderngl
from .renderer import Renderer
from .types import Camera, Scene, SunSky


def default_surface_format() -> QSurfaceFormat:
    """Return an OpenGL 3.3 Core Profile QSurfaceFormat for DennGL."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    return fmt


class DennGLWidget(QOpenGLWidget):
    """Interactive Qt6 OpenGL viewport backed by DennGL's PBR render pipeline."""

    def __init__(self, parent=None, *, tier: str = "high"):
        super().__init__(parent)
        self.setFormat(default_surface_format())
        self._tier = tier
        self._scene: Scene | None = None
        self._camera = Camera()
        self._sun_sky = SunSky()
        self._renderer: Renderer | None = None

    def set_scene(self, scene: Scene) -> None:
        self._scene = scene
        if self._renderer is not None:
            self._renderer.load_scene(scene)
        self.update()

    def set_camera(self, camera: Camera) -> None:
        self._camera = camera
        self.update()

    def set_sun_sky(self, sun_sky: SunSky) -> None:
        self._sun_sky = sun_sky
        self.update()

    def initializeGL(self) -> None:
        ctx = moderngl.create_context()
        w = max(1, int(self.width() * self.devicePixelRatioF()))
        h = max(1, int(self.height() * self.devicePixelRatioF()))
        self._renderer = Renderer(width=w, height=h, tier=self._tier, ctx=ctx)
        if self._scene is not None:
            self._renderer.load_scene(self._scene)

    def resizeGL(self, w: int, h: int) -> None:
        if self._renderer is not None:
            dpr = self.devicePixelRatioF()
            self._renderer.resize(max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self) -> None:
        if self._renderer is None or self._scene is None:
            return
        self._renderer.render(scene=None, camera=self._camera, sun_sky=self._sun_sky, frames=1)
