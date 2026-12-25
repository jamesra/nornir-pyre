"""What the user has drawn or picked on the displayed mesh: tear lines and one highlighted mesh line.

One :class:`MeshDisplayState` hangs off each ``TransformController`` so every window shows the same thing.
Display only: nothing here changes the transform, registration, or a saved ``.stos``. Tears are kept in a file
beside the ``.stos`` (``pyre.tears_file``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

import nornir_imageregistration
import numpy as np
from nornir_imageregistration.transforms import ITriangulatedTargetSpace
from numpy.typing import NDArray

from pyre import mesh_hull_affine, mesh_tears, tears_file
from pyre.interfaces.viewtype import ViewType
from pyre.mesh_tears import (
    CutMesh,
    MeshCutter,
    Tear,
    closest_points_on_segments,
    distance_to_segments,
    triangle_edges,
    with_vertex,
)
from pyre.registration_job import get_registration_job_runner
from pyre.space import Space

if TYPE_CHECKING:
    from pyre.controllers.transformcontroller import TransformController
    from pyre.views.cut_tiles import CutTileGeometry


# How close (screen px) a click must be to a mesh line, tear line or tear vertex to act on it. Chosen by eye.
PICK_TOLERANCE_PX = 8
# Colour of tear lines and the cursor that draws them. Chosen by eye.
TEAR_LINE_RGB = (255, 140, 0)


@dataclasses.dataclass(frozen=True)
class TearSnap:
    """Where a click near an existing tear lands."""

    point: NDArray[np.floating]  # In the space asked about
    tear: Tear | None  # The tear to give a new vertex at `point`; None when the click is on a vertex


class MeshDisplayState:
    """Tear lines and the highlighted mesh line of one transform controller."""

    _controller: TransformController
    _tears: tuple[Tear, ...]
    _stos_path: str | None
    _highlighted_ids: tuple[int, int] | None
    _cut: CutMesh | None
    _cut_generation: int  # tile_mesh_cache.generation that _cut was made for
    _cutter: MeshCutter
    _tile_geometry: dict[tuple, CutTileGeometry]  # Clipped tiles of _tile_geometry_cut
    _tile_geometry_cut: CutMesh | None
    _mapped_tears: dict[int, NDArray[np.floating]]
    _mapped_tears_stale: bool
    _repaint_listeners: list[Callable[[], None]]

    def __init__(self, controller: TransformController) -> None:
        self._controller = controller
        self._tears = ()
        self._stos_path = None
        self._highlighted_ids = None
        self._cut = None
        self._cut_generation = -1
        self._cutter = MeshCutter()
        self._tile_geometry = {}
        self._tile_geometry_cut = None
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
        """Replace the tear lines, save them beside the open ``.stos``, and redraw the warped image."""
        self._show_tears(tears)
        self._save_tears()
        self._controller.tile_mesh_cache.clear()
        self._controller.FireOnChangeEvent()

    def open_stos(self, path: str) -> None:
        """Show the tears saved with the ``.stos`` at *path*; call before its transform is installed."""
        self._stos_path = path
        try:
            tears = tears_file.load_tears(path)
        except (OSError, ValueError) as e:
            tears = ()
            get_registration_job_runner().show_notice(f"Tear lines not loaded: {e}")
        self._show_tears(tears)

    def stos_saved(self, path: str) -> None:
        """Keep the tears with the ``.stos`` just written to *path*, from now on the open file."""
        self._stos_path = path
        self._save_tears()

    def _save_tears(self) -> None:
        if self._stos_path is None:
            return
        try:
            tears_file.save_tears(self._stos_path, self._tears)
        except OSError as e:
            get_registration_job_runner().show_notice(f"Tear lines not saved: {e}")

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
            self._mapped_tears[id(tear)] = nornir_imageregistration.EnsureNumpyArray(
                to_space(tear.points, extrapolate=True), dtype=np.float64)
        mapped = self._mapped_tears[id(tear)]
        return mapped if np.all(np.isfinite(mapped)) else None

    def tear_vertex_near(self, point: NDArray[np.floating], space: Space,
                         tolerance: float) -> NDArray[np.floating] | None:
        """The nearest tear vertex within *tolerance* of *point*, in *space*."""
        lines = [line for tear in self._tears if (line := self.tear_points(tear, space)) is not None]
        if not lines:
            return None
        vertices = np.vstack(lines)
        distance = np.linalg.norm(vertices - point, axis=1)
        nearest = int(np.argmin(distance))
        return vertices[nearest] if distance[nearest] <= tolerance else None

    def snap_to_tear(self, point: NDArray[np.floating], space: Space, tolerance: float) -> TearSnap | None:
        """The nearest tear vertex within *tolerance* of *point* (in *space*), else the nearest place on a tear."""
        vertex = self.tear_vertex_near(point, space, tolerance)
        if vertex is not None:
            return TearSnap(vertex, None)
        best: TearSnap | None = None
        best_distance = tolerance
        for tear in self._tears:
            line = self.tear_points(tear, space)
            if line is None:
                continue
            closest = closest_points_on_segments(point, line[:-1], line[1:])
            distance = np.linalg.norm(closest - point, axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] <= best_distance:
                best, best_distance = TearSnap(closest[nearest], tear), float(distance[nearest])
        return best

    def add_tear(self, line: NDArray[np.floating], space: Space, joins: list[TearSnap]) -> None:
        """Add a tear drawn in *space*, giving every tear it joins between vertices a vertex there."""
        tears = list(self._tears)
        for join in joins:
            for i, existing in enumerate(self._tears):
                if existing is join.tear:
                    vertex = self._point_in_space(join.point, space, existing.space)
                    tears[i] = Tear(existing.space, with_vertex(tears[i].points, vertex))
        self.set_tears((*tears, Tear(space, line)))

    def _point_in_space(self, point: NDArray[np.floating], from_space: Space,
                        to_space: Space) -> NDArray[np.floating]:
        """The point of *to_space* that ``tear_points`` shows at *point* in *from_space*."""
        if from_space == to_space:
            return point
        fn = self._controller.Transform if to_space == Space.Target else self._controller.InverseTransform
        mapped = nornir_imageregistration.EnsureNumpyArray(fn(point.reshape(1, 2), extrapolate=True),
                                                           dtype=np.float64).reshape(2)
        if to_space == Space.Source:
            mapped = mesh_hull_affine.source_under_target(self._controller.TransformModel, point, mapped)
        return mapped

    def _on_transform_changed(self, *_args: object) -> None:
        self._mapped_tears_stale = True

    def _on_model_replaced(self, *_args: object) -> None:
        # Point ids start again with a new model, so an old pair would name other points.
        self._highlighted_ids = None
        self._cut = None

    def cut_mesh(self) -> CutMesh | None:
        """The triangles drawn while there are tears; None when the whole mesh is drawn.

        Called for every tile and line layer, so it answers from the cache until the controller drops its tile
        meshes, which it does whenever the points change. During a drag it stays as it was: tile vertices are
        patched in place then and refer to these triangles.
        """
        if not self._tears:
            return None
        generation = self._controller.tile_mesh_cache.generation
        if self._cut is not None and (generation == self._cut_generation
                                      or self._controller.interactive_edit_in_progress):
            return self._cut
        model = self._controller.TransformModel
        simplices = mesh_tears.display_simplices(model)
        if simplices is None:
            return None
        cut = self._cutter.cut(*mesh_tears.host_control_points(model), simplices, self._tears)
        if cut is not self._tile_geometry_cut:
            self._tile_geometry, self._tile_geometry_cut = {}, cut
        self._cut, self._cut_generation = cut, generation
        return cut

    @property
    def tile_geometry(self) -> dict[tuple, CutTileGeometry]:
        """Clipped tiles kept for the current ``cut_mesh``; emptied when that changes."""
        return self._tile_geometry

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
