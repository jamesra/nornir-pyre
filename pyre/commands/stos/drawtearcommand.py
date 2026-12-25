"""Draw a line over a tear or damaged tissue so the mesh triangles across it are not displayed."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QMouseEvent

from pyre.commands.stos.regionselectcommand import (
    RegionSelectCommand,
    RegionSelectShape,
)
from pyre.mesh_tears import Tear


class DrawTearCommand(RegionSelectCommand):
    """Started by T: the next left-drag draws one tear line. Escape or another button abandons it."""

    _path_is_closed = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, shape=RegionSelectShape.LASSO, **kwargs)

    def __str__(self) -> str:
        return "DrawTearCommand"

    def on_activate(self) -> None:
        self.parent.setCursor(Qt.CursorShape.CrossCursor)

    def on_mouse_press(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._ensure_origin(event.position().x(), event.position().y())
        super().on_mouse_press(event)

    def on_mouse_release(self, event: QMouseEvent) -> None:
        if self._origin_qt is not None:
            super().on_mouse_release(event)

    def _world_path(self) -> NDArray[np.floating]:
        """The drawn path in panel coordinates.

        Screen to panel world is a scale and an offset, so two mapped corners give every point. Mapping each
        point on its own would solve the Composite's inverse transform once per mouse sample.
        """
        path_xy = np.array(self._path_qt, dtype=np.float64).reshape(-1, 2)
        size_xy = np.array([self.parent.width(), self.parent.height()], dtype=np.float64)
        origin, corner = self._qt_to_world(0.0, 0.0), self._qt_to_world(*size_xy)
        return origin + (path_xy / size_xy)[:, ::-1] * (corner - origin)

    def _apply_path(self, world: NDArray[np.floating]) -> None:
        if len(world) >= 2 and np.all(np.isfinite(world)):
            display = self._transform_controller.mesh_display
            display.set_tears((*display.tears, Tear(self.display_space, world)))
