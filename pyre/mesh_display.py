"""What the user has drawn or picked on the displayed mesh: tear lines and one highlighted mesh line.

One :class:`MeshDisplayState` hangs off each ``TransformController`` so every window shows the same thing.
Display only: nothing here changes the transform, registration, or a saved ``.stos``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import nornir_imageregistration
import numpy as np
from nornir_imageregistration.transforms import ITriangulatedTargetSpace
from numpy.typing import NDArray

from pyre import mesh_tears
from pyre.interfaces.viewtype import ViewType
from pyre.mesh_tears import CutMesh, Tear, triangle_edges
from pyre.space import Space

if TYPE_CHECKING:
    from pyre.controllers.transformcontroller import TransformController


def distance_to_segments(point: NDArray[np.floating], starts: NDArray[np.floating],
                         ends: NDArray[np.floating]) -> NDArray[np.floating]:
    """Distance from *point* to each segment."""
    along = ends - starts
    length_sq = np.maximum((along ** 2).sum(axis=1), np.finfo(np.float64).tiny)
    t = np.clip(((point - starts) * along).sum(axis=1) / length_sq, 0.0, 1.0)
    return np.linalg.norm(starts + t[:, np.newaxis] * along - point, axis=1)


class MeshDisplayState:
    """Tear lines and the highlighted mesh line of one transform controller."""

    _controller: TransformController
    _tears: tuple[Tear, ...]
    _tears_by_stos: dict[str, tuple[Tear, ...]]
    _stos_path: str | None
    _highlighted_ids: tuple[int, int] | None
    _cut: CutMesh | None
    _cut_points: tuple[NDArray[np.floating], NDArray[np.floating]] | None
    _mapped_tears: dict[int, NDArray[np.floating]]
    _mapped_tears_stale: bool
    _repaint_listeners: list[Callable[[], None]]

    def __init__(self, controller: TransformController) -> None:
        self._controller = controller
        self._tears = ()
        self._tears_by_stos = {}
        self._stos_path = None
        self._highlighted_ids = None
        self._cut = None
        self._cut_points = None
        self._mapped_tears = {}
        self._mapped_tears_stale = False
        self._repaint_listeners = []
        controller.AddOnModelReplacedEventListener(self._on_model_replaced)
        controller.AddOnChangeEventListener(self._on_transform_changed)

    def add_repaint_listener(self, func: Callable[[], None]) -> None:
        """Call *func* when a panel must repaint its overlay (the image itself is unchanged)."""
        self._repaint_listeners.append(func)

    def _repaint_overlays(self) -> None:
        for func in self._repaint_listeners:
            func()

    @property
    def tears(self) -> tuple[Tear, ...]:
        return self._tears

    def set_tears(self, tears: tuple[Tear, ...]) -> None:
        """Replace the tear lines and redraw the warped image."""
        self._show_tears(tears)
        self._controller.tile_mesh_cache.clear()
        self._controller.FireOnChangeEvent()

    def open_stos(self, path: str) -> None:
        """Show the tears drawn earlier in this session for *path*; call before its transform is installed."""
        if self._stos_path is not None:
            self._tears_by_stos[self._stos_path] = self._tears
        self._stos_path = path
        self._show_tears(self._tears_by_stos.get(path, ()))

    def _show_tears(self, tears: tuple[Tear, ...]) -> None:
        self._tears = tears
        self._cut = None
        self._mapped_tears.clear()

    def erase_tear(self, point: NDArray[np.floating], space: Space, tolerance: float) -> None:
        """Remove the tear nearest *point* (in *space*) when it is within *tolerance*."""
        nearest: Tear | None = None
        nearest_distance = tolerance
        for tear in self._tears:
            line = self.tear_points(tear, space)
            if line is None:
                continue
            distance = float(distance_to_segments(point, line[:-1], line[1:]).min())
            if distance <= nearest_distance:
                nearest, nearest_distance = tear, distance
        if nearest is not None:
            self.set_tears(tuple(tear for tear in self._tears if tear is not nearest))

    def tear_points(self, tear: Tear, space: Space) -> NDArray[np.floating] | None:
        """*tear* in *space*, or None while the transform cannot be asked (a drag or a running alignment)."""
        if tear.space == space:
            return tear.points
        frozen = self._controller.freeze_composite_display_during_point_drag()
        if self._mapped_tears_stale and not frozen:
            self._mapped_tears.clear()
            self._mapped_tears_stale = False
        if id(tear) not in self._mapped_tears:
            if frozen:
                return None
            to_space = self._controller.Transform if space == Space.Target else self._controller.InverseTransform
            mapped = nornir_imageregistration.EnsureNumpyArray(to_space(tear.points, extrapolate=True),
                                                               dtype=np.float64)
            self._mapped_tears[id(tear)] = mapped[np.isfinite(mapped).all(axis=1)]
        mapped = self._mapped_tears[id(tear)]
        return mapped if len(mapped) >= 2 else None

    def _on_transform_changed(self, *_args: object) -> None:
        self._mapped_tears_stale = True

    def _on_model_replaced(self, *_args: object) -> None:
        # Point ids start again with a new model, so an old pair would name other points.
        self._highlighted_ids = None
        self._cut = None

    def cut_mesh(self) -> CutMesh | None:
        """The triangles drawn while there are tears; None when the whole mesh is drawn.

        Kept as it was during a drag: tile vertices are patched in place then and refer to these triangles.
        """
        if not self._tears:
            return None
        if self._cut is not None and self._controller.interactive_edit_in_progress:
            return self._cut
        model = self._controller.TransformModel
        simplices = mesh_tears.display_simplices(model)
        if simplices is None:
            return None
        points = mesh_tears.host_control_points(model)
        if self._cut is None or self._cut_points is None or not all(
                np.array_equal(old, new) for old, new in zip(self._cut_points, points, strict=True)):
            self._cut = mesh_tears.cut_mesh(*points, simplices, self._tears)
            self._cut_points = tuple(p.copy() for p in points)  # type: ignore[assignment]
        return self._cut

    def line_simplices(self, view_type: ViewType | None) -> NDArray[np.integer] | None:
        """Triangles whose edges a panel shows as mesh lines.

        Source and Composite show the triangles that warp the source image. Target shows the triangulation of
        the target points, which the inverse mapping uses, until a tear is drawn: from then on every window
        shows the cut mesh, so the same lines are missing everywhere.
        """
        cut = self.cut_mesh()
        if cut is not None:
            return cut.simplices
        model = self._controller.TransformModel
        if view_type == ViewType.Target and isinstance(model, ITriangulatedTargetSpace):
            return model.target_space_trianglulation.simplices
        return mesh_tears.display_simplices(model)

    @property
    def highlighted_line(self) -> tuple[int, int] | None:
        """Control-point rows at the ends of the highlighted mesh line, blue end first."""
        if self._highlighted_ids is None:
            return None
        first, second = (self._controller.index_for_point_id(i) for i in self._highlighted_ids)
        return None if first is None or second is None else (first, second)

    def pick_line(self, point: NDArray[np.floating], positions: NDArray[np.floating],
                  view_type: ViewType | None, tolerance: float) -> None:
        """Highlight the mesh line nearest *point* within *tolerance*, or none.

        :param positions: The control points where the clicked panel draws them.
        """
        picked: tuple[int, int] | None = None
        simplices = self.line_simplices(view_type)
        if simplices is not None and len(simplices):
            edges = triangle_edges(simplices)
            distance = distance_to_segments(point, positions[edges[:, 0]], positions[edges[:, 1]])
            nearest = int(np.argmin(distance))
            if distance[nearest] <= tolerance:
                first, second = (self._controller.point_id_for_index(int(i)) for i in edges[nearest])
                if first is not None and second is not None:
                    picked = first, second
        if picked != self._highlighted_ids:
            self._highlighted_ids = picked
            self._repaint_overlays()
