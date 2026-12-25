"""Place lines over tears or damaged tissue so the mesh triangles across them are not displayed."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import nornir_imageregistration
import numpy as np
from dependency_injector.wiring import Provide, inject
from numpy.typing import NDArray
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PyQt6.QtWidgets import QWidget

import pyre.ui
from pyre.commands import NavigationCommandBase
from pyre.commands.navigationcommandbase import DRAG_THRESHOLD_PX
from pyre.container import IContainer
from pyre.controllers.transformcontroller import TransformController
from pyre.interfaces import StatusChangeCallback
from pyre.interfaces.managers import ICommandQueue
from pyre.mesh_display import PICK_TOLERANCE_PX, TEAR_LINE_RGB, TearSnap
from pyre.space import Space

_CURSOR_SIZE_PX = 32  # The usual system cursor size.

# Navigation keys that still work while a line is being placed; the others edit the transform.
_NAVIGATION_KEYS = frozenset((Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_D,
                              Qt.Key.Key_PageUp, Qt.Key.Key_PageDown, Qt.Key.Key_L))


@dataclasses.dataclass(frozen=True)
class TearPreview:
    """What the panel shows while a line is being placed; points are in the panel's display space."""

    vertices: NDArray[np.floating]  # Placed so far, (N, 2)
    tip: NDArray[np.floating] | None  # Where the next click lands
    snapped: bool  # The tip is on an existing tear
    adds_vertex: bool  # That click would give the existing tear a new vertex


def tear_cursor() -> QCursor:
    """An orange crosshair with an open centre: other commands use the plain system crosshair."""
    pixmap = QPixmap(_CURSOR_SIZE_PX, _CURSOR_SIZE_PX)
    pixmap.fill(Qt.GlobalColor.transparent)
    middle, gap = _CURSOR_SIZE_PX // 2, _CURSOR_SIZE_PX // 8
    painter = QPainter(pixmap)
    for color, width in ((QColor(Qt.GlobalColor.black), 5), (QColor(*TEAR_LINE_RGB), 3)):  # Outline, then line.
        painter.setPen(QPen(color, width))
        for near, far in ((middle - gap, 2), (middle + gap, _CURSOR_SIZE_PX - 3)):
            painter.drawLine(near, middle, far, middle)
            painter.drawLine(middle, near, middle, far)
    painter.end()
    return QCursor(pixmap, middle, middle)


class DrawTearCommand(NavigationCommandBase):
    """Started by T, or by a click on a tear vertex, which is then the first vertex. Each click adds a vertex.

    A click on the last vertex ends the command. So does a click on an existing tear, which joins the line to it:
    at a vertex when one is near, otherwise at a new vertex on that tear. As the first click, the same places start
    a line that forks from the tear. A right-click erases the last vertex, and ends the command when none are left.
    Escape drops the line. Right-drag and the wheel still move the view.
    """

    claims_escape = True

    _line: list[NDArray[np.floating]]  # Vertices of the unfinished line, in display_space
    _joins: list[TearSnap]  # Where the line meets existing tears
    _cursor: NDArray[np.floating] | None  # In display_space
    _left_pressed: bool  # The click began in this command
    _right_press: QPointF | None  # Where a right-click began; None once it has become a pan

    @inject
    def __init__(self,
                 parent: QWidget,
                 camera: pyre.ui.Camera,
                 bounds: nornir_imageregistration.Rectangle,
                 space: Space,
                 commandqueue: ICommandQueue,
                 completed_func: StatusChangeCallback | None = None,
                 origin: NDArray[np.floating] | None = None,
                 transform_controller: TransformController = Provide[IContainer.transform_controller],
                 **_kwargs: Any) -> None:
        super().__init__(parent, transform_controller=transform_controller, camera=camera, bounds=bounds,
                         space=space, commandqueue=commandqueue, completed_func=completed_func)
        self._line = [] if origin is None else [origin]
        self._joins = []
        self._cursor = None
        self._left_pressed = False
        self._right_press = None

    def __str__(self) -> str:
        return "DrawTearCommand"

    @property
    def preview(self) -> TearPreview:
        vertices = np.array(self._line).reshape(-1, 2)
        if self._cursor is None:
            return TearPreview(vertices, None, False, False)
        if self._on_last_vertex(self._cursor):
            return TearPreview(vertices, None, True, False)
        snap = self._snap(self._cursor)
        if snap is None:
            return TearPreview(vertices, self._cursor, False, False)
        return TearPreview(vertices, snap.point, True, snap.tear is not None)

    def on_activate(self) -> None:
        self.parent.setCursor(tear_cursor())
        self.parent.update()

    @property
    def _reach(self) -> float:
        """Snapping distance in image pixels."""
        return PICK_TOLERANCE_PX / self.camera.scale

    def _on_last_vertex(self, point: NDArray[np.floating]) -> bool:
        return bool(self._line) and float(np.linalg.norm(self._line[-1] - point)) <= self._reach

    def _snap(self, point: NDArray[np.floating]) -> TearSnap | None:
        """Where on an existing tear, or on an earlier vertex of this line, *point* lands."""
        if len(self._line) > 1:
            distance = np.linalg.norm(np.array(self._line[:-1]) - point, axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] <= self._reach:
                return TearSnap(self._line[nearest], None)
        return self._transform_controller.mesh_display.snap_to_tear(point, self.display_space, self._reach)

    def _finish(self) -> None:
        """Keep the line as a tear when it has any length, and end the command."""
        if len(self._line) >= 2:
            self._transform_controller.mesh_display.add_tear(np.array(self._line), self.display_space, self._joins)
        self._line = []
        self.execute()
        self.parent.update()

    def click(self, point: NDArray[np.floating]) -> None:
        """Act on a click at a point of display_space."""
        if self._on_last_vertex(point):
            self._finish()
            return
        started = bool(self._line)
        snap = self._snap(point)
        self._line.append(point if snap is None else snap.point)
        if snap is not None:
            self._joins.append(snap)
            if started:
                self._finish()
                return
        self.parent.update()

    def erase_last_vertex(self) -> None:
        """Take back the last vertex; end the command when no vertex is left."""
        if len(self._line) <= 1:
            self.cancel()
            return
        self._line.pop()
        self.parent.update()

    def _point_under(self, event: QMouseEvent) -> NDArray[np.floating] | None:
        panel = self._stos_image_panel()
        point = None if panel is None else panel.point_at_widget_xy(event.position().x(), event.position().y())
        return point if point is not None and np.all(np.isfinite(point)) else None

    def on_mouse_press(self, event: QMouseEvent) -> None:
        self._left_pressed = event.button() == Qt.MouseButton.LeftButton
        self._right_press = event.position() if event.button() == Qt.MouseButton.RightButton else None

    def on_mouse_release(self, event: QMouseEvent) -> None:
        # Acting on release keeps the release from reaching the next command, which would clear the selection.
        if event.button() == Qt.MouseButton.LeftButton and self._left_pressed:
            self._left_pressed = False
            point = self._point_under(event)
            if point is not None:
                self.click(point)
        elif event.button() == Qt.MouseButton.RightButton and self._right_press is not None:
            self._right_press = None
            self.erase_last_vertex()

    def on_mouse_motion(self, event: QMouseEvent) -> None:
        if self._right_press is not None:
            moved = event.position() - self._right_press
            if math.hypot(moved.x(), moved.y()) < DRAG_THRESHOLD_PX:
                return  # Still a click: do not nudge the view.
            self._right_press = None
        super().on_mouse_motion(event)
        self._cursor = self._point_under(event)
        self.parent.update()

    def on_mouse_scroll(self, e: QWheelEvent) -> None:
        # With Shift or Ctrl the wheel scales or rotates the transform.
        if e.modifiers() == Qt.KeyboardModifier.NoModifier:
            super().on_mouse_scroll(e)

    def on_key_down(self, e: QKeyEvent) -> None:
        if e.key() == Qt.Key.Key_Escape:
            self.cancel()
        elif e.key() in _NAVIGATION_KEYS and e.modifiers() == Qt.KeyboardModifier.NoModifier:
            super().on_key_down(e)

    def can_execute(self) -> bool:
        return True

    def cancel(self) -> None:
        self._line = []
        super().cancel()
        self.parent.update()

    def subscribe_to_parent(self) -> None:
        self._bind_mouse_events()
        self._saved_wheelEvent = None
        self._saved_mousePressEvent = None
        self._saved_mouseMoveEvent = None
        self._saved_mouseReleaseEvent = None
        self._bind_key_events()

    def unsubscribe_to_parent(self) -> None:
        self._unbind_mouse_events()
        self._unbind_key_events()
        self.parent.unsetCursor()  # The next command sets its own at the first mouse move.
