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
import itertools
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


def triangles_crossed_by_line(points: NDArray[np.floating], simplices: NDArray[np.integer],
                              line: NDArray[np.floating]) -> NDArray[np.bool_]:
    """True for each triangle whose interior the polyline *line* enters."""
    crossed = np.zeros(len(simplices), dtype=bool)
    if len(simplices) == 0 or len(line) < 2:
        return crossed
    corners = points[simplices]
    areas = _signed_double_areas(points, simplices)
    low, high = corners.min(axis=1), corners.max(axis=1)
    edges = np.roll(corners, -1, axis=1) - corners
    for start, end in itertools.pairwise(line):
        near = np.flatnonzero(~crossed & (areas != 0)
                              & np.all(high >= np.minimum(start, end), axis=1)
                              & np.all(low <= np.maximum(start, end), axis=1))
        if near.size == 0:
            continue
        # Clip the segment against the three edges (Cyrus-Beck). `at` is >= 0 on the inner side of an edge.
        sign = np.sign(areas[near])[:, np.newaxis]
        at_start = _cross(edges[near], start - corners[near]) * sign
        at_end = _cross(edges[near], end - corners[near]) * sign
        slope = at_end - at_start
        with np.errstate(divide='ignore', invalid='ignore'):
            t = -at_start / slope
        enter = np.where(slope > 0, t, np.where((slope == 0) & (at_start <= 0), np.inf, 0.0)).max(axis=1)
        leave = np.where(slope < 0, t, 1.0).min(axis=1)
        crossed[near] = np.minimum(leave, 1.0) - np.maximum(enter, 0.0) > _CROSSING_MIN_FRACTION
    return crossed


def _edges_crossed_by_line(points: NDArray[np.floating], edges: NDArray[np.integer],
                           line: NDArray[np.floating]) -> NDArray[np.bool_]:
    """True for each (i, j) edge that the polyline *line* passes through."""
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    crossed = np.zeros(len(edges), dtype=bool)
    for start, end in itertools.pairwise(line):
        crossed |= ((_cross(end - start, a - start) * _cross(end - start, b - start) < 0)
                    & (_cross(b - a, start - a) * _cross(b - a, end - a) < 0))
    return crossed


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


def cut_mesh(source: NDArray[np.floating], target: NDArray[np.floating], simplices: NDArray[np.integer],
             tears: Sequence[Tear]) -> CutMesh:
    """Remove the triangles *tears* cross, then refill the parts of the hole that lie on one side of a tear."""
    simplices = np.array(simplices, dtype=np.intp)
    # Wind every triangle positively in source space so shared edges run in opposite directions.
    backward = _signed_double_areas(source, simplices) < 0
    simplices[backward] = simplices[backward][:, ::-1]

    def points_for(tear: Tear) -> NDArray[np.floating]:
        return source if tear.space == Space.Source else target

    def crosses(triangles: NDArray[np.integer]) -> NDArray[np.bool_]:
        crossed = np.zeros(len(triangles), dtype=bool)
        for tear in tears:
            crossed |= triangles_crossed_by_line(points_for(tear), triangles, tear.points)
        return crossed

    crossed = crosses(simplices)
    if not np.any(crossed):
        return CutMesh(simplices, simplices[:0], 0, np.empty((0, 2), dtype=np.intp))
    refill = _refill_cavity(source, target, simplices[crossed], crosses)
    outline, _ = _boundary_chain(simplices)
    hull_edges = np.array(list(outline.values()), dtype=np.intp).reshape(-1, 2)
    torn = np.zeros(len(hull_edges), dtype=bool)
    for tear in tears:
        torn |= _edges_crossed_by_line(points_for(tear), hull_edges, tear.points)
    return CutMesh(np.vstack((simplices[~crossed], refill)), simplices[crossed], len(refill), hull_edges[torn])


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
