"""Cut the displayed control-point mesh along tear lines the user draws (display only).

A mesh triangle that spans a tear stretches the tissue on one side to the tissue on the other, which smears
the warped source image. ``cut_mesh`` drops every triangle a tear line passes through. The dropped triangles
form a cavity; some of it lies wholly on one side of the tear and only shared a triangle with the other side.
That part is filled again with the triangles between any of its corners that no tear crosses. Flipping edges
gives less (freeing a point that several crossing triangles share takes flips that gain nothing on their own), and
working inward from the outline misses a point whose own triangles were all cut (numbers in the nornir-pyre commits).

The transform is never changed; registration, saved files and builds do not see the tears.
All points are (Y, X).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import nornir_imageregistration
import numpy as np
import scipy.sparse.csgraph
from nornir_imageregistration.transforms import IGridTransform, ITriangulatedSourceSpace
from numpy.typing import NDArray

from pyre.space import Space

# Fraction of a line segment that must lie inside a triangle to count as crossing it. Only separates a real
# crossing from a line that touches a corner, where rounding leaves a few machine epsilons.
_CROSSING_MIN_FRACTION = float(np.sqrt(np.finfo(np.float64).eps))

# Segments tried at a time when looking for a pair's first crossing. Speed only; 8 to 64 take the same time.
_CROSSING_BATCH = 16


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


def _outline_edges(simplices: NDArray[np.integer]) -> NDArray[np.integer]:
    """Directed edges on the outline of a set of consistently wound triangles."""
    edges = simplices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    both = {tuple(edge) for edge in edges.tolist()}
    return edges[[(b, a) not in both for a, b in edges.tolist()]]


def _connected_parts(simplices: NDArray[np.integer]) -> list[NDArray[np.integer]]:
    """Split triangles into the groups that share edges."""
    edges = np.sort(simplices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, edge = np.unique(edges, axis=0, return_inverse=True)
    triangle = np.repeat(np.arange(len(simplices)), 3)
    touches = scipy.sparse.coo_matrix((np.ones(len(triangle)), (triangle, edge.reshape(-1))))
    count, label = scipy.sparse.csgraph.connected_components(touches @ touches.T, directed=False)
    return [simplices[label == part] for part in range(count)]


def _segments_cross(a: NDArray[np.floating], b: NDArray[np.floating], c: NDArray[np.floating],
                    d: NDArray[np.floating]) -> NDArray[np.bool_]:
    """(N, M) True where segment a-b crosses c-d at an inner point of both."""
    a, b = a[:, np.newaxis], b[:, np.newaxis]
    return ((_cross(d - c, a - c) * _cross(d - c, b - c) < 0) & (_cross(b - a, c - a) * _cross(b - a, d - a) < 0))


def _pairs_clear_of(pairs: NDArray[np.integer], points: NDArray[np.floating], starts: NDArray[np.floating],
                    ends: NDArray[np.floating]) -> NDArray[np.integer]:
    """The *pairs* of points whose joining line crosses none of the segments starts-ends.

    Most pairs cross something, so the segments are tried in batches, each spread over the whole list, and a pair
    is dropped at its first crossing.
    """
    batches = max(len(starts) // _CROSSING_BATCH, 1)
    for first in range(batches):
        crossing = _segments_cross(points[pairs[:, 0]], points[pairs[:, 1]], starts[first::batches], ends[first::batches])
        pairs = pairs[~crossing.any(axis=1)]
    return pairs


def _in_triangles(points: NDArray[np.floating], corners: NDArray[np.floating]) -> NDArray[np.bool_]:
    """True for each point in or on any of the positively wound (T, 3, 2) *corners*."""
    edges = np.roll(corners, -1, axis=1) - corners
    return np.all(_cross(edges, points[:, np.newaxis, np.newaxis] - corners) >= 0, axis=2).any(axis=1)


def _refill_part(source: NDArray[np.floating], target: NDArray[np.floating], removed: NDArray[np.integer],
                 tear_segments: Sequence[tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]],
                 ) -> NDArray[np.integer]:
    """Triangles that fill one part of the hole as far as the tears allow, smallest circumcircle first (as Delaunay).

    Candidates are all triangles between corners of the part that lie in it, hold no other corner, are crossed by no
    tear, and are wound positively in both spaces, so the refill never folds the image.

    :param removed: The part's triangles, wound positively in source space.
    :param tear_segments: (control points, starts, ends) for each space that has tears.
    """
    rows = np.unique(removed)
    points = source[rows]
    hole = np.searchsorted(rows, removed)
    hole_corners = points[hole]

    # Lines between corners that leave both ends into the hole, cross nothing, and lie in the hole.
    enters = np.zeros((len(points), len(points)), dtype=bool)
    for k in range(3):
        corner = hole[:, k]
        toward = points[np.newaxis] - points[corner][:, np.newaxis]
        after, before = (points[hole[:, (k + step) % 3]] - points[corner] for step in (1, 2))
        np.logical_or.at(enters, corner, (_cross(after[:, np.newaxis], toward) >= 0)
                         & (_cross(toward, before[:, np.newaxis]) >= 0))
    pairs = np.column_stack(np.nonzero(np.triu(enters & enters.T, 1)))
    outline = _outline_edges(hole)
    pairs = _pairs_clear_of(pairs, points, points[outline[:, 0]], points[outline[:, 1]])
    for control_points, starts, ends in tear_segments:
        pairs = _pairs_clear_of(pairs, control_points[rows], starts, ends)
    pairs = pairs[_in_triangles((points[pairs[:, 0]] + points[pairs[:, 1]]) / 2, hole_corners)]

    # Triangles whose three sides are such lines.
    joined = np.zeros_like(enters)
    joined[pairs[:, 0], pairs[:, 1]] = True
    pair, third = np.nonzero(joined[pairs[:, 0]] & joined[pairs[:, 1]])
    triangles = np.column_stack((pairs[pair], third))
    backward = _signed_double_areas(points, triangles) < 0
    triangles[backward] = triangles[backward][:, ::-1]
    triangles = triangles[(_signed_double_areas(points, triangles) > 0)
                          & (_signed_double_areas(target[rows], triangles) > 0)]
    corners = points[triangles]
    sides = np.roll(corners, -1, axis=1) - corners
    held = np.all(_cross(sides[:, np.newaxis], points[np.newaxis, :, np.newaxis] - corners[:, np.newaxis]) >= 0, axis=2)
    triangles = triangles[held.sum(axis=1) == 3]  # Its own corners only.
    triangles = triangles[_in_triangles(points[triangles].mean(axis=1), hole_corners)]
    for control_points, starts, ends in tear_segments:  # A tear can also lie wholly inside a triangle.
        triangles = triangles[~_triangles_crossed(control_points[rows], triangles, starts, ends)]

    corners = points[triangles]
    lengths = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    triangles = triangles[np.argsort(lengths.prod(axis=1) / _signed_double_areas(points, triangles), kind='stable')]
    lines, line_of = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0,
                               return_inverse=True)
    crossing = _segments_cross(points[lines[:, 0]], points[lines[:, 1]], points[lines[:, 0]], points[lines[:, 1]])
    blocked = np.zeros(len(lines), dtype=bool)
    taken: set[tuple[int, int]] = set()  # Sides of lines: each borders one triangle.
    chosen = []
    for i, ((a, b, c), its_lines) in enumerate(zip(triangles.tolist(), line_of.reshape(-1, 3), strict=True)):
        its_sides = {(a, b), (b, c), (c, a)}
        if blocked[its_lines].any() or taken & its_sides:
            continue
        taken |= its_sides
        blocked |= crossing[its_lines].any(axis=0)
        chosen.append(i)
    return rows[triangles[chosen]]


class MeshCutter:
    """Cuts one mesh along tears, and after a change works out again only what the change can affect.

    - A tear is tested against the mesh once. Moving target points re-tests only target-space tears, and only against
      the triangles at the moved points; moving or adding source points starts over, as it changes the triangles.
    - The hole falls into parts that share no edge. A part is refilled again only when its triangles, the position of
      one of its corners, or the tears changed.
    - The same :class:`CutMesh` object is returned while the result is the same, so callers can cache against it.
    """

    _source: NDArray[np.floating]
    _target: NDArray[np.floating]
    _given: NDArray[np.integer]  # The triangles as passed in
    _simplices: NDArray[np.intp]  # The same, wound positively in source space
    _tears: tuple[Tear, ...]
    _crossed: dict[int, NDArray[np.bool_]]  # By id() of the tears in _tears
    _cut: CutMesh | None
    _refills: dict[bytes, NDArray[np.integer]]  # By the triangles of the part of the hole they fill

    def __init__(self) -> None:
        self._source = self._target = np.empty((0, 2))
        self._given = np.empty((0, 3), dtype=np.intp)
        self._simplices = self._given
        self._tears = ()
        self._crossed = {}
        self._cut = None
        self._refills = {}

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
        result = self._refill(source, target, removed, moved, reuse=same_mesh and same_tears)
        if previous is not None and all(np.array_equal(getattr(result, field.name), getattr(previous, field.name))
                                        for field in dataclasses.fields(CutMesh)):
            return previous
        self._cut = result
        return result

    def _refill(self, source: NDArray[np.floating], target: NDArray[np.floating], removed: NDArray[np.intp],
                moved: NDArray[np.bool_], reuse: bool) -> CutMesh:
        if len(removed) == 0:
            return CutMesh(self._simplices, removed, 0, np.empty((0, 2), dtype=np.intp))
        tear_segments = []
        for space, points in ((Space.Source, source), (Space.Target, target)):
            lines = [tear.points for tear in self._tears if tear.space == space]
            if lines:
                tear_segments.append((points, np.vstack([line[:-1] for line in lines]),
                                      np.vstack([line[1:] for line in lines])))

        refills = {}
        for part in _connected_parts(removed):
            key = part.tobytes()
            earlier = self._refills.get(key) if reuse and not np.any(moved[part]) else None
            refills[key] = _refill_part(source, target, part, tear_segments) if earlier is None else earlier
        self._refills = refills
        refill = np.vstack(list(refills.values()))

        kept = self._simplices[~np.any(list(self._crossed.values()), axis=0)]
        # Only an outline edge of a removed triangle can be torn.
        kept_edges = {tuple(edge) for edge in triangle_edges(kept).tolist()}
        hull_edges = np.array([edge for edge in _outline_edges(removed).tolist() if tuple(sorted(edge)) not in kept_edges],
                              dtype=np.intp).reshape(-1, 2)
        torn = np.zeros(len(hull_edges), dtype=bool)
        for points, starts, ends in tear_segments:
            torn |= _segments_cross(points[hull_edges[:, 0]], points[hull_edges[:, 1]], starts, ends).any(axis=1)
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
