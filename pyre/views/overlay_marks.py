"""Lines, dots and rings drawn over a panel in OpenGL, sized in screen pixels.

They are part of the GL scene because every panel repaints on each mouse move of a drag, and opening a Qt painter on
a GL widget costs about 17 ms per repaint however little it draws (2026-12-24): with three panels, dragging a point
no longer kept up. Edges fade to transparent over one pixel, so no multisampling is needed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Color = tuple[int, int, int]

_EDGE_FADE_PX = 1.0
_CIRCLE_SIDES = 20  # Smooth at the few-pixel radii used here.
_MAX_VERTICES = int(np.iinfo(np.uint16).max)  # Per draw: indices are 16-bit.
_FADE_ALPHA = np.array([0.0, 1.0, 1.0, 0.0])
# Three quads joining four parallel strips of vertices, for one step along a line or circle: rows are strip numbers
# at this step (0-3) and at the next (4-7).
_STRIP_TRIANGLES = np.array([[s, s + 1, s + 4, s + 1, s + 5, s + 4] for s in range(3)]).reshape(-1, 3)


def _rgb(color: Color) -> NDArray[np.floating]:
    return np.array(color, dtype=np.float64) / 255.0


class OverlayMarks:
    """Collects marks at Qt widget positions (x, y), then draws them together."""

    def __init__(self) -> None:
        self.batches: list[tuple[NDArray[np.floating], NDArray[np.integer]]] = []

    def _add(self, positions: NDArray[np.floating], colors: NDArray[np.floating], triangles: NDArray[np.integer]) -> None:
        vertices = np.hstack((positions, colors))
        if self.batches and len(self.batches[-1][0]) + len(vertices) <= _MAX_VERTICES:
            before, earlier = self.batches[-1]
            self.batches[-1] = np.vstack((before, vertices)), np.vstack((earlier, triangles + len(before)))
        else:
            self.batches.append((vertices, triangles))

    def add_line(self, points: NDArray[np.floating], width: float, color: Color, end_color: Color | None = None) -> None:
        """A polyline; with *end_color*, every segment blends from *color* to it."""
        per_segment = 8
        limit = _MAX_VERTICES // per_segment
        for first in range(0, len(points) - 1, limit):
            part = points[first:first + limit + 1]
            along = np.diff(part, axis=0)
            length = np.linalg.norm(along, axis=1)
            starts, ends, along = part[:-1][length > 0], part[1:][length > 0], along[length > 0]
            if len(along) == 0:
                continue
            normal = np.column_stack((-along[:, 1], along[:, 0])) / length[length > 0][:, np.newaxis]
            half = width / 2
            offsets = np.array([-half - _EDGE_FADE_PX, -half, half, half + _EDGE_FADE_PX])
            sides = normal[:, np.newaxis] * offsets[:, np.newaxis]
            positions = np.concatenate((starts[:, np.newaxis] + sides, ends[:, np.newaxis] + sides), axis=1)
            rgba = np.empty((per_segment, 4))
            rgba[:4, :3], rgba[4:, :3] = _rgb(color), _rgb(color if end_color is None else end_color)
            rgba[:, 3] = np.tile(_FADE_ALPHA, 2)
            triangles = _STRIP_TRIANGLES + per_segment * np.arange(len(along))[:, np.newaxis, np.newaxis]
            self._add(positions.reshape(-1, 2), np.tile(rgba, (len(along), 1)), triangles.reshape(-1, 3))

    def add_circles(self, centers: NDArray[np.floating], radius: float, color: Color,
                    line_width: float | None = None) -> None:
        """Filled dots, or rings when *line_width* is given."""
        half = radius if line_width is None else line_width / 2
        middle = 0.0 if line_width is None else radius
        # A dot is a ring whose inner edges meet at the centre.
        radii = np.array([max(middle - half - _EDGE_FADE_PX, 0.0), max(middle - half, 0.0), middle + half,
                          middle + half + _EDGE_FADE_PX])
        angle = np.linspace(0.0, 2 * np.pi, _CIRCLE_SIDES, endpoint=False)
        unit = np.column_stack((np.cos(angle), np.sin(angle)))
        shape = (unit[:, np.newaxis] * radii[:, np.newaxis]).reshape(-1, 2)
        rgba = np.empty((len(shape), 4))
        rgba[:, :3] = _rgb(color)
        rgba[:, 3] = np.tile(_FADE_ALPHA if line_width is not None else [1.0, 1.0, 1.0, 0.0], _CIRCLE_SIDES)
        triangles = (_STRIP_TRIANGLES + 4 * np.arange(_CIRCLE_SIDES)[:, np.newaxis, np.newaxis]).reshape(-1, 3)
        triangles %= len(shape)
        limit = _MAX_VERTICES // len(shape)
        for first in range(0, len(centers), limit):
            part = centers[first:first + limit]
            offsets = len(shape) * np.arange(len(part))[:, np.newaxis, np.newaxis]
            self._add((part[:, np.newaxis] + shape).reshape(-1, 2), np.tile(rgba, (len(part), 1)),
                      (triangles + offsets).reshape(-1, 3))

    def draw(self, widget_size: tuple[int, int]) -> None:
        """Draw over the current framebuffer of a widget of (width, height)."""
        if not self.batches:
            return
        from OpenGL import GL as gl

        from pyre.gl_engine.shaders import vertex_color_shader
        if not vertex_color_shader.initialized:
            return
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        try:
            for vertices, triangles in self.batches:
                on_screen = vertices.copy()
                on_screen[:, 0] = 2.0 * vertices[:, 0] / widget_size[0] - 1.0
                on_screen[:, 1] = 1.0 - 2.0 * vertices[:, 1] / widget_size[1]  # Qt's y runs down.
                vertex_color_shader.draw(on_screen, triangles)
        finally:
            gl.glDisable(gl.GL_BLEND)
            gl.glEnable(gl.GL_DEPTH_TEST)
