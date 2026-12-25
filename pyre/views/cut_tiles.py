"""Image tile meshes for a control-point mesh that tears have cut (see ``pyre.mesh_tears``).

The normal tile mesh samples the transform on an 8 x 8 lattice per tile, whose triangles straddle control-point
triangles. That would leave smeared strips beside a removed triangle, so a cut tile is built from the
control-point triangles themselves, clipped to the tile. Outside the control-point hull the normal tile
triangles are used, less the strips that continue an outline edge a tear crosses.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.spatial
from nornir_imageregistration.transforms import IGridTransform
from nornir_imageregistration.transforms.transform_type import TransformType
from nornir_imageregistration.transforms.triangulation import (
    apply_barycentric_stencil,
    barycentric_weights_in_triangle,
)
from numpy.typing import NDArray

from pyre import mesh_hull_affine, mesh_tears
from pyre.mesh_tears import CutMesh
from pyre.space import Space
from pyre.views import gltiles

if TYPE_CHECKING:
    from pyre.controllers.tile_mesh_cache import TileMeshCpuEntry

# A half-plane (a, b, c) holds the points with a*y + b*x + c >= 0.
HalfPlanes = NDArray[np.floating]
Polygon = NDArray[np.floating]


def _clip(polygon: Polygon, plane: NDArray[np.floating]) -> Polygon:
    """The part of a convex polygon inside a half-plane; fewer than 3 rows when nothing is left."""
    height = polygon @ plane[:2] + plane[2]
    inside = height >= 0
    if inside.all():
        return polygon
    if not inside.any():
        return polygon[:0]
    corners = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        if inside[i]:
            corners.append(polygon[i])
        if inside[i] != inside[j]:
            corners.append(polygon[i] + (polygon[j] - polygon[i]) * (height[i] / (height[i] - height[j])))
    return np.array(corners)


def _clip_all(polygon: Polygon, planes: HalfPlanes) -> Polygon:
    for plane in planes:
        polygon = _clip(polygon, plane)
        if len(polygon) < 3:
            return polygon[:0]
    return polygon


def _subtract(polygon: Polygon, planes: HalfPlanes) -> list[Polygon]:
    """Convex pieces of *polygon* outside the convex region bounded by *planes*."""
    heights = polygon @ planes[:, :2].T + planes[:, 2]
    if np.any(heights.max(axis=0) <= 0):
        return [polygon]
    pieces = []
    for plane in planes[heights.min(axis=0) < 0]:
        piece = _clip(polygon, -plane)
        if len(piece) >= 3:
            pieces.append(piece)
        polygon = _clip(polygon, plane)
        if len(polygon) < 3:
            break
    return pieces


def _triangle_planes(corners: NDArray[np.floating]) -> HalfPlanes:
    """Half-planes of a triangle wound positively in (y, x), as ``CutMesh.simplices`` are in source space."""
    along = np.roll(corners, -1, axis=0) - corners
    normals = np.column_stack((-along[:, 1], along[:, 0]))
    return np.column_stack((normals, -(normals * corners).sum(axis=1)))


def _torn_strip_planes(start: NDArray[np.floating], end: NDArray[np.floating],
                       hull_center: NDArray[np.floating]) -> HalfPlanes:
    """The region outside the hull whose nearest outline edge is start-end."""
    along = end - start
    outward = np.array([-along[1], along[0]])
    if outward @ (hull_center - start) > 0:
        outward = -outward
    return np.array([[*outward, -outward @ start], [*along, -along @ start], [*-along, along @ end]])


def _overlapping(corners: NDArray[np.floating], low: NDArray[np.floating],
                 high: NDArray[np.floating]) -> NDArray[np.intp]:
    """Rows of (T, 3, 2) *corners* whose bounding box meets the box low..high."""
    return np.flatnonzero(np.all((corners.max(axis=1) > low) & (corners.min(axis=1) < high), axis=1))


class _TileBuilder:
    """Collects triangles in source space with the control-point stencil of every vertex."""

    def __init__(self) -> None:
        self.points: list[NDArray[np.floating]] = []
        self.owners: list[NDArray[np.integer]] = []  # Control-point triangle of each vertex, -1 outside the hull
        self.triangles: list[NDArray[np.integer]] = []
        self.count = 0

    def add(self, points: NDArray[np.floating], owners: NDArray[np.integer],
            triangles: NDArray[np.integer]) -> None:
        self.points.append(points)
        self.owners.append(owners)
        self.triangles.append(triangles + self.count)
        self.count += len(points)

    def add_polygons(self, polygons: Iterable[Polygon], owner: int) -> None:
        for polygon in polygons:
            if len(polygon) >= 3:
                fan = np.arange(1, len(polygon) - 1)
                self.add(polygon, np.full(len(polygon), owner),
                         np.column_stack((np.zeros_like(fan), fan, fan + 1)))


def build_cut_tile_mesh_cpu(transform: Any, cut: CutMesh, grid_coords: tuple[int, int],
                            texture_size: tuple[int, int], *, extrapolate: bool = True) -> TileMeshCpuEntry:
    """CPU mesh of one source-image tile, warped into target space, with the torn triangles left out."""
    from pyre.controllers.tile_mesh_cache import TileMeshCpuEntry

    rect = gltiles._tile_bounding_rect(grid_coords, texture_size)
    low = np.array(rect.BottomLeft, dtype=np.float64)
    high = low + np.array(rect.Size, dtype=np.float64)
    source, target = mesh_tears.host_control_points(transform)
    # An RBF bends inside a control-point triangle, so it also needs the lattice cells there.
    piecewise_affine = isinstance(transform, IGridTransform) or transform.type == TransformType.MESH
    lattice = gltiles._tile_grid_points(rect).astype(np.float64)
    cells = lattice[scipy.spatial.Delaunay(lattice).simplices]
    hull = -scipy.spatial.ConvexHull(source).equations  # Inside is >= 0.
    in_hull = np.all(cells @ hull[:, :2].T + hull[:, 2] >= 0, axis=(1, 2))

    builder = _TileBuilder()
    corners = source[cut.simplices]
    near = _overlapping(corners, low, high)
    if piecewise_affine:
        whole = np.all((corners[near] >= low) & (corners[near] <= high), axis=(1, 2))
        inside = near[whole]
        builder.add(corners[inside].reshape(-1, 2), np.repeat(inside, 3), np.arange(3 * len(inside)).reshape(-1, 3))
        tile_planes = np.array([[1, 0, -low[0]], [-1, 0, high[0]], [0, 1, -low[1]], [0, -1, high[1]]])
        for t in near[~whole]:
            builder.add_polygons([_clip_all(corners[t], tile_planes)], int(t))
    else:
        # Cells away from the hole stay as they are; the rest are clipped to the triangles that are drawn.
        by_hole = np.zeros(len(cells), dtype=bool)
        for hole in source[cut.removed]:
            by_hole[_overlapping(cells, hole.min(axis=0), hole.max(axis=0))] = True
        intact = ~by_hole & (in_hull | (len(cut.torn_hull_edges) == 0))
        builder.add_polygons(cells[intact], -1)
        cells, in_hull = cells[~intact], in_hull[~intact]
        for t in near:
            planes = _triangle_planes(corners[t])
            touching = _overlapping(cells, corners[t].min(axis=0), corners[t].max(axis=0))
            builder.add_polygons((_clip_all(cells[c], planes) for c in touching), int(t))

    hull_center = source.mean(axis=0)
    strips = [_torn_strip_planes(source[a], source[b], hull_center) for a, b in cut.torn_hull_edges]
    for cell in cells[~in_hull]:
        pieces = _subtract(cell, hull)
        for strip in strips:
            pieces = [left for piece in pieces for left in _subtract(piece, strip)]
        builder.add_polygons(pieces, -1)

    if builder.count == 0:
        empty = np.zeros((0, 8), dtype=np.float32)
        return TileMeshCpuEntry(vertices=empty, indices=np.zeros(0, dtype=np.uint16))
    points, owners = np.vstack(builder.points), np.concatenate(builder.owners)
    # Neighbouring triangles repeat their shared corners; merging keeps large grids within 16-bit indices.
    _, first, merged = np.unique(points, axis=0, return_index=True, return_inverse=True)
    points, owners = points[first], owners[first]
    triangles = merged.reshape(-1)[np.vstack(builder.triangles)]
    if len(points) > np.iinfo(np.uint16).max:
        raise ValueError(f"Tile {grid_coords} needs {len(points)} vertices; tile meshes have 16-bit indices")

    in_mesh = owners >= 0
    mapped = np.empty_like(points)
    exact = in_mesh & piecewise_affine
    if exact.any():
        rows = cut.simplices[owners[exact]]
        weights, _ = barycentric_weights_in_triangle(points[exact], *(source[rows[:, k]] for k in range(3)))
        mapped[exact] = apply_barycentric_stencil(rows, weights, target)
    if not exact.all():
        mapped[~exact] = gltiles._point_pairs_to_numpy_f64(
            mesh_hull_affine.map_points(transform, points[~exact], forward=True, extrapolate=extrapolate))
    vertices = gltiles._render_data_with_cached_simplices(
        np.hstack((mapped, points)), rect, Space.Source, triangles, require_valid_topology=False)

    # Which control points carry a vertex while they are dragged; None for a grid, patched from its lattice.
    stencil, stencil_weights = gltiles._mesh_barycentric_stencil(vertices, transform)
    if stencil is not None and exact.any():
        stencil[exact], stencil_weights[exact] = rows, weights  # type: ignore[index]
    return TileMeshCpuEntry(
        vertices=vertices, indices=triangles.flatten().astype(np.uint16), point_count=len(points),
        cp_indices=stencil, cp_weights=stencil_weights,
        cp_targets=None if stencil is None else target.copy())
