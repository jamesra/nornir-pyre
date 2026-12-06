"""Tests for TransformController.TransformModel replace / same-object refresh."""

from __future__ import annotations

import unittest

import numpy as np
from nornir_imageregistration.transforms import (
    CenteredSimilarity2DTransform,
    MeshWithRBFFallback,
)
from PyQt6.QtWidgets import QApplication

from pyre.controllers.transformcontroller import TransformController
from pyre.observable import ObservableSet


def _mesh() -> MeshWithRBFFallback:
    points = np.array([
        [0.0, 0.0, 100.0, 100.0],
        [0.0, 100.0, 100.0, 200.0],
        [100.0, 0.0, 200.0, 100.0],
        [100.0, 100.0, 200.0, 200.0],
    ], dtype=np.float64)
    return MeshWithRBFFallback(points)


def _rigid() -> CenteredSimilarity2DTransform:
    return CenteredSimilarity2DTransform(
        target_offset=(0.0, 0.0),
        source_rotation_center=(50.0, 50.0),
        angle=0.0,
        scalar=1.0,
    )


def _flush_coalesced_change() -> None:
    """Deliver QTimer-coalesced OnChange when a QApplication already exists."""
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


class TestTransformModelReplace(unittest.TestCase):
    def test_new_model_fires_replaced_and_change(self) -> None:
        controller = TransformController(_mesh())
        replaced: list[object] = []
        changed: list[object] = []
        controller.AddOnModelReplacedEventListener(
            lambda c, old, new: replaced.append((old, new)))
        controller.AddOnChangeEventListener(lambda c: changed.append(c))

        new_model = _mesh()
        controller.TransformModel = new_model
        _flush_coalesced_change()

        self.assertEqual(len(replaced), 1)
        self.assertIs(replaced[0][1], new_model)
        self.assertGreaterEqual(len(changed), 1)

    def test_same_object_reassign_still_fires_change(self) -> None:
        """Refine often returns the transform it mutated; UI must still refresh."""
        model = _mesh()
        controller = TransformController(model)
        replaced: list[object] = []
        changed: list[object] = []
        controller.AddOnModelReplacedEventListener(
            lambda c, old, new: replaced.append((old, new)))
        controller.AddOnChangeEventListener(lambda c: changed.append(c))

        # Mutate in place the way RefineTransform / TranslateFixed can.
        points = np.asarray(model.points, dtype=np.float64).copy()
        points[:, 0:2] += 5.0
        model.points = points

        controller.TransformModel = model
        _flush_coalesced_change()

        self.assertEqual(replaced, [], "same identity should not look like a replace")
        self.assertGreaterEqual(len(changed), 1)
        np.testing.assert_allclose(controller.points[:, 0:2], points[:, 0:2], atol=1e-5)

    def test_apply_external_transform_forces_replace_and_change(self) -> None:
        model = _mesh()
        controller = TransformController(model)
        replaced: list[object] = []
        changed: list[object] = []
        controller.AddOnModelReplacedEventListener(
            lambda c, old, new: replaced.append((old, new)))
        controller.AddOnChangeEventListener(lambda c: changed.append(c))

        # Simulate a stuck coalesced-change flag from a bad worker-thread notify.
        controller._change_event_pending = True

        points = np.asarray(model.points, dtype=np.float64).copy()
        points[:, 0:2] += 12.0
        model.points = points
        controller.apply_external_transform(model)

        self.assertEqual(len(replaced), 1)
        self.assertIsNone(replaced[0][0])
        self.assertIs(replaced[0][1], model)
        self.assertGreaterEqual(len(changed), 1)
        self.assertFalse(controller._change_event_pending)
        np.testing.assert_allclose(controller.points[:, 0:2], points[:, 0:2], atol=1e-5)

    def test_apply_external_transform_replaces_with_new_model(self) -> None:
        controller = TransformController(_mesh())
        new_model = _mesh()
        controller.apply_external_transform(new_model)
        self.assertIs(controller.TransformModel, new_model)

    def test_model_replace_clears_ui_selection(self) -> None:
        """Leftover mesh selection must not survive convert-to-rigid (blocks scale)."""
        selection = ObservableSet(initial_set={0, 2})
        controller = TransformController(_mesh(), selected_points=selection)
        self.assertTrue(controller.has_ui_control_point_selection())

        controller.TransformModel = _rigid()

        self.assertFalse(controller.has_ui_control_point_selection())
        self.assertEqual(len(selection), 0)
        self.assertEqual(len(controller.selected_points), 0)

    def test_apply_external_transform_clears_ui_selection(self) -> None:
        selection = ObservableSet(initial_set={1})
        controller = TransformController(_mesh(), selected_points=selection)
        controller.apply_external_transform(_mesh())
        self.assertFalse(controller.has_ui_control_point_selection())
        self.assertEqual(len(selection), 0)

    def test_same_object_reassign_keeps_ui_selection(self) -> None:
        selection = ObservableSet(initial_set={0})
        model = _mesh()
        controller = TransformController(model, selected_points=selection)
        controller.TransformModel = model
        self.assertTrue(controller.has_ui_control_point_selection())
        self.assertEqual(selection, {0})

    def test_selected_points_is_the_shared_selection(self) -> None:
        """Selecting through the controller shows in the set the panels draw (git-d5's Pyre render script, 2026-12-06:
        points added to controller.selected_points were never drawn)."""
        selection = ObservableSet(initial_set=None)
        controller = TransformController(_mesh(), selected_points=selection)
        controller.selected_points.add(2)
        self.assertIs(controller.selected_points, selection)
        self.assertEqual(selection, {2})
        self.assertTrue(controller.has_ui_control_point_selection())

    def test_selected_points_without_a_shared_set(self) -> None:
        controller = TransformController(_mesh())
        controller.selected_points.add(1)
        self.assertEqual(controller.selected_points, {1})
        controller.TransformModel = _rigid()
        self.assertEqual(len(controller.selected_points), 0)


if __name__ == "__main__":
    unittest.main()
