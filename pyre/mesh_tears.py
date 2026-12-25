"""Cut the displayed control-point mesh along tear lines the user draws (display only).

A mesh triangle that spans a tear stretches the tissue on one side to the tissue on the other, which smears
the warped source image. ``cut_mesh`` drops every triangle a tear line passes through. The dropped triangles
form a cavity; some of it lies wholly on one side of the tear and only shared a triangle with the other side.
That part is filled again by clipping ears off the cavity boundary: a triangle over two consecutive boundary
edges that no tear crosses. This gives what flipping edges would, and also reaches triangles that single flips
cannot, because freeing a point that several crossing triangles share takes flips that gain nothing on their own
(measurement in the nornir-pyre commit that added this module).

The transform is never changed; registration, saved files and builds do not see the tears.
All points are (Y, X).
"""

from __future__ import annotations

import dataclasses
import heapq
from collections.abc import Callable, Sequence
from typing import Any

import nornir_imageregistration
import numpy as np
from nornir_imageregistration.transforms import IGridTransform, ITriangulatedSourceSpace
from numpy.typing import NDArray

from pyre.space import Space

# Fraction of a line segment that must lie inside a triangle to count as crossing it. Only separates a real
# crossing from a line that touches a corner, where rounding leaves a few machine epsilons.
_CROSSING_MIN_FRACTION = float(np.sqrt(np.finfo(np.float64).eps))


@dataclasses.dataclass(frozen=True)
class Tear:
    """A line drawn over damaged tissue, in the coordinates of the image it was drawn on."""

    space: Space
    points: NDArray[np.floating]


def closest_points_on_segments(point: NDArray[np.floating], starts: NDArray[np.floating],
                               ends: NDArray[np.floating]) -> NDArray[np.floating]:
    """The point of each segment nearest *point*."""
    along = ends - starts
    length_sq = np.maximum((along ** 2).sum(axis=1), np.finfo(np.float64).tiny)
    t = np.clip(((point - starts) * along).sum(axis=1) / length_sq, 0.0, 1.0)
    return starts + t[:, np.newaxis] * along


def distance_to_segments(point: NDArray[np.floating], starts: NDArray[np.floating],
                         ends: NDArray[np.floating]) -> NDArray[np.floating]:
    """Distance from *point* to each segment."""
    return np.linalg.norm(closest_points_on_segments(point, starts, ends) - point, axis=1)


def with_vertex(line: NDArray[np.floating], point: NDArray[np.floating]) -> NDArray[np.floating]:
    """*line* with *point* added as a vertex on its nearest segment."""
    segment = int(np.argmin(distance_to_segments(point, line[:-1], line[1:])))
    return np.insert(line, segment + 1, point, axis=0)


@dataclasses.dataclass(frozen=True)
class CutMesh:
    """The control-point triangles that are drawn, after removing those a tear crosses."""

    simplices: NDArray[np.intp]  # Kept and rebuilt triangles, rows of the control-point array
    removed: NDArray[np.intp]  # Triangles of the uncut mesh that a tear crosses
    rebuilt_count: int  # Triangles added back beside the tear
    torn_hull_edges: NDArray[np.intp]  # Outline edges of the uncut mesh that a tear crosses, (E, 2)


def _cross(a: NDArray[np.floating], b: NDArray[np.floating]) -> NDArray[np.floating]:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _signed_double_areas(points: NDArray[np.floating], simplices: NDArray[np.integer]) -> NDArray[np.floating]:
    corners = points[simplices]
    return _cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def _triangles_crossed(points: NDArray[np.floating], simplices: NDArray[np.integer], starts: NDArray[np.floating],
                       ends: NDArray[np.floating]) -> NDArray[np.bool_]:
    """True for each triangle whose interior any of the segments starts-ends enters."""
    crossed = np.zeros(len(simplices), dtype=bool)
    if len(simplices) == 0 or len(starts) == 0:
        return crossed
    corners = points[simplices]
    areas = _signed_double_areas(points, simplices)
    low, high = corners.min(axis=1), corners.max(axis=1)
    segment_low, segment_high = np.minimum(starts, ends), np.maximum(starts, ends)
    near = areas[:, np.newaxis] != 0
    for axis in (0, 1):
        near = (near & (high[:, axis, np.newaxis] >= segment_low[:, axis])
                & (low[:, axis, np.newaxis] <= segment_high[:, axis]))
    triangle, segment = np.nonzero(near)
    # Clip each segment against the three edges (Cyrus-Beck). `at` is >= 0 on the inner side of an edge.
    corners = corners[triangle]
    edges = np.roll(corners, -1, axis=1) - corners
    sign = np.sign(areas[triangle])[:, np.newaxis]
    at_start = _cross(edges, starts[segment][:, np.newaxis] - corners) * sign
    at_end = _cross(edges, ends[segment][:, np.newaxis] - corners) * sign
    slope = at_end - at_start
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -at_start / slope
    enter = np.where(slope > 0, t, np.where((slope == 0) & (at_start <= 0), np.inf, 0.0)).max(axis=1, initial=0.0)
    leave = np.where(slope < 0, t, 1.0).min(axis=1, initial=1.0)
    crossed[triangle[leave - enter > _CROSSING_MIN_FRACTION]] = True
    return crossed


def triangles_crossed_by_line(points: NDArray[np.floating], simplices: NDArray[np.integer],
                              line: NDArray[np.floating]) -> NDArray[np.bool_]:
    """True for each triangle whose interior the polyline *line* enters."""
    return _triangles_crossed(points, simplices, line[:-1], line[1:])


def _edges_crossed(points: NDArray[np.floating], edges: NDArray[np.integer], starts: NDArray[np.floating],
                   ends: NDArray[np.floating]) -> NDArray[np.bool_]:
    """True for each (i, j) edge that any of the segments starts-ends passes through."""
    a, b = points[edges[:, 0], np.newaxis], points[edges[:, 1], np.newaxis]
    return np.any((_cross(ends - starts, a - starts) * _cross(ends - starts, b - starts) < 0)
                  & (_cross(b - a, starts - a) * _cross(b - a, ends - a) < 0), axis=1)


def _boundary_chain(simplices: NDArray[np.integer]) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """Directed outline edges of a set of consistently wound triangles, and the edge that follows each.

    Edges are half-edge numbers. The follower is found by turning about the shared corner through the
    set's own triangles, so a corner visited twice (a pinch) stays two separate chains.
    """
    half_edge: dict[tuple[int, int], int] = {}
    for t, (a, b, c) in enumerate(simplices.tolist()):
        half_edge[a, b], half_edge[b, c], half_edge[c, a] = 3 * t, 3 * t + 1, 3 * t + 2
    ends = {number: edge for edge, number in half_edge.items()}
    outline = {number: edge for number, edge in ends.items() if (edge[1], edge[0]) not in half_edge}

    def following(number: int) -> int:
        def successor(n: int) -> int:
            return n - 2 if n % 3 == 2 else n + 1

        candidate = successor(number)
        while candidate not in outline:
            u, v = ends[candidate]
            candidate = successor(half_edge[v, u])
        return candidate

    return outline, {number: following(number) for number in outline}


def _refill_cavity(source: NDArray[np.floating], target: NDArray[np.floating], cavity: NDArray[np.intp],
                   crosses: Callable[[NDArray[np.integer]], NDArray[np.bool_]]) -> NDArray[np.intp]:
    """Triangles over the cavity boundary that no tear crosses, smallest circumcircle first (as in Delaunay).

    *cavity* is wound positively in source space. A triangle is used only when it is wound positively in both
    spaces, so the refill never folds the image, and when it holds no other cavity point.
    """
    outline, follower = _boundary_chain(cavity)
    leader = {after: number for number, after in follower.items()}
    corners = np.unique(cavity)
    corner_points = source[corners]
    refill: list[tuple[int, int, int]] = []
    queue: list[tuple[float, int, int]] = []

    def consider(number: int) -> None:
        after = follower[number]
        (a, b), (_, c) = outline[number], outline[after]
        if a == c:
            return
        triangle = np.array([[a, b, c]])
        area = float(_signed_double_areas(source, triangle)[0])
        if area <= 0 or float(_signed_double_areas(target, triangle)[0]) <= 0:
            return
        p = source[triangle[0]]
        inner = np.ones(len(corners), dtype=bool)
        for i in range(3):
            inner &= _cross(p[(i + 1) % 3] - p[i], corner_points - p[i]) >= 0
        if np.any(inner & ~np.isin(corners, triangle)) or bool(crosses(triangle)[0]):
            return
        sides = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        heapq.heappush(queue, (float(np.prod(sides)) / area, number, after))

    for number in outline:
        consider(number)
    next_number = 3 * len(cavity)
    while queue:
        _, number, after = heapq.heappop(queue)
        if number not in outline or after not in outline or follower[number] != after:
            continue  # One of its edges was used by an earlier triangle.
        (a, b), (_, c) = outline.pop(number), outline.pop(after)
        refill.append((a, b, c))
        before, beyond = leader.pop(number), follower.pop(after)
        del follower[number], leader[after]
        if before == after:
            continue  # The chain is closed: this triangle filled its last gap.
        outline[next_number] = (a, c)
        follower[before], leader[next_number] = next_number, before
        follower[next_number], leader[beyond] = beyond, next_number
        consider(before)
        consider(next_number)
        next_number += 1
    return np.array(refill, dtype=np.intp).reshape(-1, 3)


class MeshCutter:
    """Cuts one mesh along tears, and after a change works out again only what the change can affect.

    - A tear is tested against the mesh once. Moving target points re-tests only target-space tears, and only against
      the triangles at the moved points; moving or adding source points starts over, as it changes the triangles.
    - The hole is refilled again only when the crossed triangles, a corner of the hole, or the tears changed.
    - The same :class:`CutMesh` object is returned while the result is the same, so callers can cache against it.
    """

    _source: NDArray[np.floating]
    _target: NDArray[np.floating]
    _given: NDArray[np.integer]  # The triangles as passed in
    _simplices: NDArray[np.intp]  # The same, wound positively in source space
    _tears: tuple[Tear, ...]
    _crossed: dict[int, NDArray[np.bool_]]  # By id() of the tears in _tears
    _cut: CutMesh | None

    def __init__(self) -> None:
        self._source = self._target = np.empty((0, 2))
        self._given = np.empty((0, 3), dtype=np.intp)
        self._simplices = self._given
        self._tears = ()
        self._crossed = {}
        self._cut = None

    def cut(self, source: NDArray[np.floating], target: NDArray[np.floating], simplices: NDArray[np.integer],
            tears: Sequence[Tear]) -> CutMesh:
        """Remove the triangles *tears* cross, then refill the parts of the hole on one side of a tear."""
        same_mesh = (self._cut is not None and np.array_equal(simplices, self._given)
                     and np.array_equal(source, self._source))
        if same_mesh:
            moved = np.any(target != self._target, axis=1)
        else:
            self._crossed = {}
            self._source, self._given = source.copy(), np.array(simplices)
            self._simplices = np.array(simplices, dtype=np.intp)
            # Wind every triangle positively in source space so shared edges run in opposite directions.
            backward = _signed_double_areas(source, self._simplices) < 0
            self._simplices[backward] = self._simplices[backward][:, ::-1]
            moved = np.zeros(len(target), dtype=bool)

        at_moved = np.any(moved[self._simplices], axis=1)
        crossed_by = {}
        for tear in tears:
            points = source if tear.space == Space.Source else target
            crossed = self._crossed.get(id(tear))
            if crossed is None:
                crossed = triangles_crossed_by_line(points, self._simplices, tear.points)
            elif tear.space == Space.Target and at_moved.any():
                crossed = crossed.copy()
                crossed[at_moved] = triangles_crossed_by_line(points, self._simplices[at_moved], tear.points)
            crossed_by[id(tear)] = crossed
        removed = self._simplices[np.any(list(crossed_by.values()), axis=0)] if crossed_by else self._simplices[:0]

        same_tears = len(tears) == len(self._tears) and all(a is b for a, b in zip(tears, self._tears, strict=True))
        previous = self._cut if same_mesh else None
        self._target, self._tears, self._crossed = target.copy(), tuple(tears), crossed_by
        if (previous is not None and same_tears and np.array_equal(removed, previous.removed)
                and not np.any(moved[removed])):
            return previous
        result = self._refill(source, target, removed)
        if previous is not None and all(np.array_equal(getattr(result, field.name), getattr(previous, field.name))
                                        for field in dataclasses.fields(CutMesh)):
            return previous
        self._cut = result
        return result

    def _refill(self, source: NDArray[np.floating], target: NDArray[np.floating],
                removed: NDArray[np.intp]) -> CutMesh:
        if len(removed) == 0:
            return CutMesh(self._simplices, removed, 0, np.empty((0, 2), dtype=np.intp))
        # All segments of one space are tested together; there can be hundreds, and the refill asks many times.
        by_space = []
        for space, points in ((Space.Source, source), (Space.Target, target)):
            lines = [tear.points for tear in self._tears if tear.space == space]
            if lines:
                by_space.append((points, np.vstack([line[:-1] for line in lines]),
                                 np.vstack([line[1:] for line in lines])))

        def crosses(triangles: NDArray[np.integer]) -> NDArray[np.bool_]:
            crossed = np.zeros(len(triangles), dtype=bool)
            for points, starts, ends in by_space:
                crossed |= _triangles_crossed(points, triangles, starts, ends)
            return crossed

        kept = self._simplices[~np.any(list(self._crossed.values()), axis=0)]
        refill = _refill_cavity(source, target, removed, crosses)
        # Only an outline edge of a removed triangle can be torn.
        outline, _ = _boundary_chain(removed)
        kept_edges = {tuple(edge) for edge in triangle_edges(kept).tolist()}
        hull_edges = np.array([edge for edge in outline.values() if tuple(sorted(edge)) not in kept_edges],
                              dtype=np.intp).reshape(-1, 2)
        torn = np.zeros(len(hull_edges), dtype=bool)
        for points, starts, ends in by_space:
            torn |= _edges_crossed(points, hull_edges, starts, ends)
        return CutMesh(np.vstack((kept, refill)), removed, len(refill), hull_edges[torn])


def cut_mesh(source: NDArray[np.floating], target: NDArray[np.floating], simplices: NDArray[np.integer],
             tears: Sequence[Tear]) -> CutMesh:
    """Cut a mesh once; see :class:`MeshCutter`."""
    return MeshCutter().cut(source, target, simplices, tears)


def grid_dimensions(transform: IGridTransform) -> tuple[int, int]:
    """(rows, columns) of a grid transform's control-point lattice."""
    dims = getattr(transform, 'grid_dims', None)
    if dims is None:
        dims = transform.grid.grid_dims
    return int(dims[0]), int(dims[1])


def regular_grid_cell_simplices(ny: int, nx: int) -> NDArray[np.intp]:
    """Two triangles per cell of a row-major (ny, nx) lattice."""
    if ny < 2 or nx < 2:
        return np.empty((0, 3), dtype=np.intp)
    i, j = np.mgrid[0:ny - 1, 0:nx - 1]
    a = i * nx + j
    b = a + 1
    c = a + nx
    d = c + 1
    return np.concatenate(
        (
            np.stack((a, c, b), axis=-1).reshape(-1, 3),
            np.stack((b, c, d), axis=-1).reshape(-1, 3),
        ),
        axis=0).astype(np.intp)


def triangle_edges(simplices: NDArray[np.integer]) -> NDArray[np.integer]:
    """Each edge of the (T, 3) *simplices* once, as sorted (E, 2) vertex rows."""
    simplices = np.asarray(simplices)
    return np.unique(np.sort(np.vstack((simplices[:, :2], simplices[:, 1:], simplices[:, ::2])), axis=1),
                        axis=0)


def display_simplices(model: Any) -> NDArray[np.integer] | None:
    """Triangles, over control-point rows, that carry the source image into target space; None without a mesh."""
    if isinstance(model, IGridTransform):
        return regular_grid_cell_simplices(*grid_dimensions(model))
    if not isinstance(model, ITriangulatedSourceSpace):
        model = getattr(model, '_forward_rbf', None)  # TwoWayRBFWithLinearCorrection
    if isinstance(model, ITriangulatedSourceSpace):
        return model.source_space_trianglulation.simplices
    return None


def host_control_points(model: Any) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """(source, target) control points of *model* as host float64 arrays."""
    return (nornir_imageregistration.EnsureNumpyArray(model.SourcePoints, dtype=np.float64),
            nornir_imageregistration.EnsureNumpyArray(model.TargetPoints, dtype=np.float64))
