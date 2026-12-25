"""Tears cut the displayed mesh: no drawn triangle crosses one, and as little as possible is lost."""

from __future__ import annotations

import unittest

import numpy as np
import scipy.spatial
from nornir_imageregistration.transforms import ConvertTransform, MeshWithRBFFallback
from nornir_imageregistration.transforms.transform_type import TransformType
from numpy.typing import NDArray

from pyre.controllers.transformcontroller import TransformController
from pyre.interfaces.viewtype import ViewType
from pyre.mesh_tears import (
    CutMesh,
    Tear,
    _signed_double_areas,
    cut_mesh,
    display_simplices,
    host_control_points,
    triangles_crossed_by_line,
)
from pyre.space import Space
from pyre.views import cut_tiles

IMAGE_SIDE_PX = 2000.0
TILE_PX = 1024
GAP_PX = 300.0  # How far the tear has opened: target points right of it moved this much.


def _torn_mesh(seed: int = 3, count: int = 250) -> MeshWithRBFFallback:
    """Scattered points whose right half is displaced, as across a tear at x = IMAGE_SIDE_PX / 2."""
    source = np.random.default_rng(seed).uniform(0, IMAGE_SIDE_PX, (count, 2))
    target = source + np.where(source[:, 1:] > IMAGE_SIDE_PX / 2, [[0.0, GAP_PX]], [[0.0, 0.0]])
    return MeshWithRBFFallback(np.hstack((target, source)))


def _middle_line(low: float, high: float) -> NDArray[np.floating]:
    return np.array([[low, IMAGE_SIDE_PX / 2], [high, IMAGE_SIDE_PX / 2]])


FULL_TEAR = Tear(Space.Source, _middle_line(-100.0, IMAGE_SIDE_PX + 100.0))
SHORT_TEAR = Tear(Space.Source, _middle_line(600.0, 1300.0))


def _cut(model: object, *tears: Tear) -> CutMesh:
    simplices = display_simplices(model)
    assert simplices is not None
    return cut_mesh(*host_control_points(model), simplices, tears)


def _area(points: NDArray[np.floating], simplices: NDArray[np.integer]) -> float:
    return float(np.abs(_signed_double_areas(points, simplices)).sum() / 2)


class TestCrossing(unittest.TestCase):

    TRIANGLE = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])

    def _crosses(self, *line: tuple[float, float]) -> bool:
        rows = np.array([[0, 1, 2]])
        results = {bool(triangles_crossed_by_line(self.TRIANGLE, order, np.array(line, dtype=float))[0])
                   for order in (rows, rows[:, ::-1])}
        self.assertEqual(1, len(results), "the answer must not depend on winding")
        return results.pop()

    def test_lines_through_into_and_inside_cross(self) -> None:
        self.assertTrue(self._crosses((-5, 2), (15, 2)))
        self.assertTrue(self._crosses((2, 2), (20, 20)))
        self.assertTrue(self._crosses((2, 2), (3, 3)))

    def test_lines_beside_or_touching_do_not(self) -> None:
        self.assertFalse(self._crosses((8, 8), (20, 20)))
        self.assertFalse(self._crosses((-5, 0), (15, 0)))  # Along an edge.
        self.assertFalse(self._crosses((-5, 5), (5, -5)))  # Through one corner.


class TestCutMesh(unittest.TestCase):

    def test_drawn_triangles_avoid_the_tear_and_never_overlap(self) -> None:
        for seed in range(8):
            for tear in (FULL_TEAR, SHORT_TEAR):
                with self.subTest(seed=seed, full=tear is FULL_TEAR):
                    model = _torn_mesh(seed)
                    source, target = host_control_points(model)
                    cut = _cut(model, tear)
                    self.assertFalse(triangles_crossed_by_line(source, cut.simplices, tear.points).any())
                    self.assertGreater(len(cut.removed), 0)
                    rebuilt = cut.simplices[len(cut.simplices) - cut.rebuilt_count:]
                    self.assertTrue(np.all(_signed_double_areas(target, rebuilt) > 0), "a rebuilt triangle folds")
                    # Drawn triangles are disjoint: every random point lies in at most one, and only in the old mesh.
                    query = np.random.default_rng(seed).uniform(0, IMAGE_SIDE_PX, (400, 2))
                    corners = source[cut.simplices]
                    edges = np.roll(corners, -1, axis=1) - corners
                    offset = query[:, None, None, :] - corners[None]
                    side = edges[None, ..., 0] * offset[..., 1] - edges[None, ..., 1] * offset[..., 0]
                    self.assertLessEqual(int(np.all(side > 0, axis=2).sum(axis=1).max()), 1)

    def test_part_of_the_hole_is_refilled(self) -> None:
        model = _torn_mesh()
        source, _ = host_control_points(model)
        cut = _cut(model, FULL_TEAR)
        self.assertGreater(cut.rebuilt_count, 0)
        whole = _area(source, display_simplices(model))  # type: ignore[arg-type]
        self.assertGreater(_area(source, cut.simplices), whole - _area(source, cut.removed))
        self.assertLess(_area(source, cut.simplices), whole)

    def test_a_flip_keeps_a_corner_that_only_shared_a_triangle_with_the_far_side(self) -> None:
        # Square with the diagonal from corner 0 to 2; the tear cuts corner 1 off, crossing both triangles.
        points = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 10.0], [10.0, 0.0]])
        tear = Tear(Space.Source, np.array([[-1.0, 4.0], [6.0, 11.0]]))
        cut = cut_mesh(points, points, np.array([[0, 1, 2], [0, 2, 3]]), [tear])
        self.assertEqual([{0, 2, 3}], [set(row) for row in cut.simplices.tolist()])
        flipped = cut_mesh(points, points, np.array([[0, 1, 3], [1, 2, 3]]), [tear])
        self.assertEqual([{0, 2, 3}], [set(row) for row in flipped.simplices.tolist()])

    def test_a_target_space_tear_is_tested_at_target_positions(self) -> None:
        model = _torn_mesh()
        _, target = host_control_points(model)
        middle_of_gap = IMAGE_SIDE_PX / 2 + GAP_PX / 2
        tear = Tear(Space.Target, np.array([[-100.0, middle_of_gap], [IMAGE_SIDE_PX + 100.0, middle_of_gap]]))
        cut = _cut(model, tear)
        self.assertFalse(triangles_crossed_by_line(target, cut.simplices, tear.points).any())
        # Every triangle that spans the gap is gone, so none is stretched any more.
        moved = target[:, 1] - host_control_points(model)[0][:, 1] > GAP_PX / 2
        self.assertTrue(np.all(np.ptp(moved[cut.simplices].astype(int), axis=1) == 0))

    def test_a_tear_outside_the_mesh_changes_nothing(self) -> None:
        cut = _cut(_torn_mesh(), Tear(Space.Source, np.array([[-500.0, -500.0], [-400.0, -300.0]])))
        self.assertEqual((0, 0, 0), (len(cut.removed), cut.rebuilt_count, len(cut.torn_hull_edges)))


class TestCutTiles(unittest.TestCase):

    def _tiles(self, model: object, *tears: Tear) -> list:
        cut = _cut(model, *tears)
        side = int(np.ceil(IMAGE_SIDE_PX / TILE_PX))
        return [cut_tiles.build_cut_tile_mesh_cpu(model, cut, (ix, iy), (TILE_PX, TILE_PX))
                for ix in range(side) for iy in range(side)]

    @staticmethod
    def _triangles(tiles: list, first_column: int) -> NDArray[np.floating]:
        """(T, 3, 2) drawn triangles in (Y, X): column 3 is source X, column 0 target X."""
        return np.vstack([tile.vertices[:, [first_column + 1, first_column]][tile.indices.reshape(-1, 3)]
                          for tile in tiles]).astype(np.float64)

    def _drawn_area(self, tiles: list) -> float:
        triangles = self._triangles(tiles, 3)
        return _area(triangles.reshape(-1, 2), np.arange(3 * len(triangles)).reshape(-1, 3))

    def test_tiles_draw_everything_except_the_hole(self) -> None:
        mesh = _torn_mesh()
        models = {
            'mesh': mesh,
            'grid': ConvertTransform(mesh, TransformType.GRID, grid_dims=(12, 12),
                                     source_image_shape=(int(IMAGE_SIDE_PX), int(IMAGE_SIDE_PX))),
            'rbf': ConvertTransform(mesh, TransformType.RBF),
        }
        image_area = (np.ceil(IMAGE_SIDE_PX / TILE_PX) * TILE_PX) ** 2
        for name, model in models.items():
            with self.subTest(name):
                source, _ = host_control_points(model)
                cut = _cut(model, SHORT_TEAR)  # Inside the hull, so nothing outside it is dropped.
                hole = _area(source, display_simplices(model)) - _area(source, cut.simplices)  # type: ignore[arg-type]
                self.assertGreater(hole, 0)
                drawn = self._drawn_area(self._tiles(model, SHORT_TEAR))
                np.testing.assert_allclose(drawn + hole, image_area, rtol=np.finfo(np.float32).eps * 100)

    def test_nothing_is_stretched_across_the_tear(self) -> None:
        mesh = _torn_mesh()
        tiles = self._tiles(mesh, FULL_TEAR)
        source, target = self._triangles(tiles, 3), self._triangles(tiles, 0)
        # Outside the hull the continuation is fitted to points on both sides, so it still bends a little there.
        in_hull = scipy.spatial.Delaunay(host_control_points(mesh)[0]).find_simplex(source.mean(axis=1)) >= 0
        stretch = np.ptp(target[..., 1], axis=1) - np.ptp(source[..., 1], axis=1)
        # Clipping leaves slivers thinner than a pixel along the hull; they cover no pixel centre.
        areas = np.abs(_signed_double_areas(source.reshape(-1, 2), np.arange(3 * len(source)).reshape(-1, 3))) / 2
        visible = in_hull & (areas > np.linalg.norm(np.ptp(source, axis=1), axis=1))
        self.assertGreater(int(visible.sum()), 0)
        self.assertLess(float(np.abs(stretch[visible]).max()), 1.0)

    def test_vertices_map_as_the_transform_maps_them_away_from_the_tear(self) -> None:
        mesh = _torn_mesh()
        for tile in self._tiles(mesh, SHORT_TEAR):
            source, target = tile.vertices[:, [4, 3]].astype(np.float64), tile.vertices[:, [1, 0]]
            far = (np.abs(source[:, 1] - IMAGE_SIDE_PX / 2) > IMAGE_SIDE_PX / 4)
            hull = scipy.spatial.Delaunay(host_control_points(mesh)[0]).find_simplex(source) >= 0
            np.testing.assert_allclose(mesh.Transform(source[far & hull]), target[far & hull], atol=0.05)


class TestMeshDisplayState(unittest.TestCase):

    def setUp(self) -> None:
        self.controller = TransformController(_torn_mesh())
        self.display = self.controller.mesh_display

    def test_drawing_and_erasing_never_touch_the_transform(self) -> None:
        before = self.controller.copy_points()
        self.assertIsNone(self.display.cut_mesh())
        self.display.set_tears((FULL_TEAR,))
        self.assertIsNotNone(self.display.cut_mesh())
        self.display.erase_tear(np.array([500.0, IMAGE_SIDE_PX / 2 + 50.0]), Space.Source, tolerance=10.0)
        self.assertEqual(1, len(self.display.tears))
        self.display.erase_tear(np.array([500.0, IMAGE_SIDE_PX / 2 + 5.0]), Space.Source, tolerance=10.0)
        self.assertIsNone(self.display.cut_mesh())
        np.testing.assert_array_equal(before, self.controller.copy_points())

    def test_moving_a_point_updates_the_cut(self) -> None:
        self.display.set_tears((SHORT_TEAR,))
        first = self.display.cut_mesh()
        self.assertIs(first, self.display.cut_mesh())
        self.controller.MovePoint(0, ImageDX=5.0, ImageDY=0.0, space=Space.Target)
        self.assertIsNot(first, self.display.cut_mesh())

    def test_tears_come_back_with_their_file(self) -> None:
        self.display.open_stos('a.stos')
        self.display.set_tears((SHORT_TEAR,))
        self.display.open_stos('b.stos')
        self.assertEqual((), self.display.tears)
        self.display.open_stos('a.stos')
        self.assertEqual((SHORT_TEAR,), self.display.tears)

    def test_every_window_shows_the_same_lines_once_there_is_a_tear(self) -> None:
        self.display.set_tears((SHORT_TEAR,))
        lines = [self.display.line_simplices(v) for v in (ViewType.Source, ViewType.Target, ViewType.Composite)]
        self.assertTrue(all(np.array_equal(lines[0], other) for other in lines[1:]))

    def test_a_click_near_a_line_picks_it_and_a_click_elsewhere_clears_it(self) -> None:
        repaints: list[int] = []
        self.display.add_repaint_listener(lambda: repaints.append(1))
        source, _ = host_control_points(self.controller.TransformModel)
        a, b = sorted(self.display.line_simplices(ViewType.Source)[0, :2].tolist())  # type: ignore[index]
        middle = (source[a] + source[b]) / 2
        self.display.pick_line(middle, source, ViewType.Source, tolerance=1.0)
        self.assertEqual((a, b), self.display.highlighted_line)
        self.display.pick_line(np.array([-900.0, -900.0]), source, ViewType.Source, tolerance=1.0)
        self.assertIsNone(self.display.highlighted_line)
        self.assertEqual(2, len(repaints))

    def test_a_new_model_clears_the_highlight(self) -> None:
        source, _ = host_control_points(self.controller.TransformModel)
        a, b = self.display.line_simplices(ViewType.Source)[0, :2]  # type: ignore[index]
        self.display.pick_line((source[a] + source[b]) / 2, source, ViewType.Source, tolerance=1.0)
        self.controller.TransformModel = _torn_mesh(seed=9)
        self.assertIsNone(self.display.highlighted_line)


if __name__ == '__main__':
    unittest.main()
