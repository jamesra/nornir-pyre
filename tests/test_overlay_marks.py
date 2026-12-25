"""Tear lines and markers are GL geometry sized in screen pixels, never a Qt painter on the GL panel."""

from __future__ import annotations

import unittest

import numpy as np

from pyre.ui.widgets import imagetransformviewpanel
from pyre.views.overlay_marks import OverlayMarks

COLOR = (255, 0, 0)


def _covered_area(marks: OverlayMarks) -> float:
    """Total area of the drawn triangles, weighted by their mean alpha."""
    total = 0.0
    for vertices, triangles in marks.batches:
        corners = vertices[triangles]
        a, b = corners[:, 1, :2] - corners[:, 0, :2], corners[:, 2, :2] - corners[:, 0, :2]
        total += float((np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2 * corners[:, :, 5].mean(axis=1)).sum())
    return total


class TestOverlayMarks(unittest.TestCase):

    def test_a_line_covers_its_length_times_its_width(self) -> None:
        marks = OverlayMarks()
        marks.add_line(np.array([[0.0, 0.0], [30.0, 40.0], [30.0, 140.0]]), 4.0, COLOR)
        # The fade adds half its width on each side.
        self.assertAlmostEqual((50.0 + 100.0) * (4.0 + 1.0), _covered_area(marks))

    def test_dots_and_rings_cover_their_area(self) -> None:
        dot, ring = OverlayMarks(), OverlayMarks()
        dot.add_circles(np.array([[10.0, 10.0]]), 20.0, COLOR)
        ring.add_circles(np.array([[10.0, 10.0]]), 20.0, COLOR, line_width=2.0)
        # A 20-sided polygon has 98% of its circle's area; the fade adds half a pixel at each edge.
        self.assertAlmostEqual(1.0, _covered_area(dot) / (np.pi * 20.5 ** 2), delta=0.03)
        self.assertAlmostEqual(1.0, _covered_area(ring) / (np.pi * (21.5 ** 2 - 18.5 ** 2)), delta=0.03)

    def test_a_gradient_runs_from_one_end_to_the_other(self) -> None:
        marks = OverlayMarks()
        marks.add_line(np.array([[0.0, 0.0], [100.0, 0.0]]), 4.0, (0, 0, 255), (255, 0, 0))
        vertices = marks.batches[0][0]
        np.testing.assert_array_equal(vertices[vertices[:, 0] == 0.0][:, 2:5], np.tile([0.0, 0.0, 1.0], (4, 1)))
        np.testing.assert_array_equal(vertices[vertices[:, 0] == 100.0][:, 2:5], np.tile([1.0, 0.0, 0.0], (4, 1)))

    def test_long_lines_stay_within_16_bit_indices(self) -> None:
        marks = OverlayMarks()
        points = np.column_stack((np.arange(20_000.0), np.zeros(20_000)))
        marks.add_line(points, 2.0, COLOR)
        marks.add_circles(points, 3.0, COLOR)
        self.assertGreater(len(marks.batches), 1)
        for vertices, triangles in marks.batches:
            self.assertLessEqual(len(vertices), np.iinfo(np.uint16).max)
            self.assertLess(int(triangles.max()), len(vertices))
        self.assertAlmostEqual(19_999 * 3.0, sum(_covered_area(m) for m in [self._line_only(points)]))

    @staticmethod
    def _line_only(points: np.ndarray) -> OverlayMarks:
        marks = OverlayMarks()
        marks.add_line(points, 2.0, COLOR)
        return marks

    def test_repeated_points_and_single_points_draw_nothing(self) -> None:
        marks = OverlayMarks()
        marks.add_line(np.array([[5.0, 5.0], [5.0, 5.0]]), 2.0, COLOR)
        marks.add_line(np.array([[5.0, 5.0]]), 2.0, COLOR)
        self.assertEqual([], marks.batches)

    def test_tears_do_not_turn_on_the_qt_painter(self) -> None:
        # Opening it costs ~17 ms per repaint and panel, which stalled point drags.
        with open(imagetransformviewpanel.__file__, encoding='utf-8') as f:
            enabled = [line.strip() for line in f if '_overlay_paint_enabled =' in line]
        self.assertEqual(['self._glpanel._overlay_paint_enabled = lambda: self._settings.ui.show_control_point_ids'],
                         enabled)


if __name__ == '__main__':
    unittest.main()
