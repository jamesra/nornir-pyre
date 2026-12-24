"""M (match views) puts the requested Target point at the Composite and Source centers.

The Source/Composite camera center must be the source point whose forward transform (what the
Composite panel draws) lands on the Target point. InverseTransform alone misses where the mesh bends,
because the two directions interpolate over different triangulations.
"""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from nornir_imageregistration.transforms.meshwithrbffallback import MeshWithRBFFallback
from pyre.commands.defaulttransformcommand import DefaultTransformCommand
from pyre.commands.navigationcommandbase import NavigationCommandBase
from pyre.controllers.transformcontroller import TransformController
from pyre.mesh_hull_affine import (
    _FORWARD_INVERSE_TOLERANCE as LOOKAT_REFINE_TOLERANCE_PX,
)
from pyre.observable import ObservableSet
from pyre.space import Space
from pyre.views.composite_display import camera_lookat_from_target_space

GRID_SIDE = 9
GRID_SPACING_PX = 100.0
BEND_PX = 25.0  # random displacement of each source point, enough to give the two triangulations different edges


def _bent_mesh() -> MeshWithRBFFallback:
    rng = np.random.default_rng(20261223)
    ys, xs = np.meshgrid(np.arange(GRID_SIDE) * GRID_SPACING_PX, np.arange(GRID_SIDE) * GRID_SPACING_PX,
                         indexing='ij')
    target = np.column_stack((ys.ravel(), xs.ravel()))
    source = target + rng.normal(0.0, BEND_PX, target.shape)
    return MeshWithRBFFallback(np.hstack((target, source)))


class TestMatchViewLookat(unittest.TestCase):

    def test_the_composite_center_lands_on_the_target_point(self) -> None:
        model = _bent_mesh()
        controller = TransformController(model)
        rng = np.random.default_rng(7)
        inner = (GRID_SIDE - 1) * GRID_SPACING_PX
        plain_misses, refined_misses = [], []
        for target in rng.uniform(GRID_SPACING_PX, inner - GRID_SPACING_PX, (50, 2)):
            source = camera_lookat_from_target_space(controller, target, Space.Source)
            landed = np.asarray(model.Transform(source.reshape(1, 2))).ravel()
            refined_misses.append(float(np.hypot(*(landed - target))))
            plain = np.asarray(model.Transform(model.InverseTransform(target.reshape(1, 2)))).ravel()
            plain_misses.append(float(np.hypot(*(plain - target))))
        plain_misses, refined_misses = np.array(plain_misses), np.array(refined_misses)
        # The fixture must exercise the problem: the plain inverse misses somewhere.
        self.assertGreater(plain_misses.max(), LOOKAT_REFINE_TOLERANCE_PX)
        # Never worse than the plain inverse; points in folds may not converge, the rest land exactly.
        self.assertTrue(np.all(refined_misses <= plain_misses + 1e-9))
        self.assertLessEqual(float(np.median(refined_misses)), LOOKAT_REFINE_TOLERANCE_PX)
        self.assertGreater(int(np.sum(refined_misses <= LOOKAT_REFINE_TOLERANCE_PX)),
                           int(np.sum(plain_misses <= LOOKAT_REFINE_TOLERANCE_PX)))

    def test_a_target_camera_keeps_the_point(self) -> None:
        controller = TransformController(_bent_mesh())
        point = np.array([350.0, 420.0])
        np.testing.assert_array_equal(point, camera_lookat_from_target_space(controller, point, Space.Target))


class TestMatchViewsUsesTheSelectedPoint(unittest.TestCase):
    """With one control point selected, M centres the views on it instead of the view centre."""

    VIEW_CENTRE = np.array([-1.0, -1.0])

    def _command(self, selected: set[int]) -> DefaultTransformCommand:
        command = object.__new__(DefaultTransformCommand)
        command._transform_controller = TransformController(_bent_mesh())
        command._selected_points = ObservableSet(selected)
        return command

    def _match_point(self, selected: set[int]) -> np.ndarray:
        command = self._command(selected)
        with mock.patch.object(NavigationCommandBase, '_match_views_target_point', return_value=self.VIEW_CENTRE):
            return np.asarray(command._match_views_target_point())

    def test_one_selected_point_is_the_centre(self) -> None:
        index = 12
        expected = _bent_mesh().TargetPoints[index]
        np.testing.assert_array_equal(expected, self._match_point({index}))

    def test_no_selection_or_several_use_the_view_centre(self) -> None:
        np.testing.assert_array_equal(self.VIEW_CENTRE, self._match_point(set()))
        np.testing.assert_array_equal(self.VIEW_CENTRE, self._match_point({3, 4}))


if __name__ == '__main__':
    unittest.main()
