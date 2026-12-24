"""Tests for STOS control-point visibility against panel cameras."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import nornir_imageregistration
import numpy as np
from nornir_imageregistration.transforms.meshwithrbffallback import MeshWithRBFFallback
from pyre.controllers.transformcontroller import TransformController
from pyre.interfaces.viewtype import ViewType
from pyre.space import Space
from pyre.ui.camera import Camera
from pyre.ui.control_point_visibility import (
    control_point_visible_in_stos_views,
    point_yx_in_camera_view,
)


def _mesh(n_points: int = 4) -> MeshWithRBFFallback:
    points = np.array(
        [
            [float(i * 10), float(i * 20), float(i * 100), float(i * 200)]
            for i in range(n_points)
        ],
        dtype=np.float64,
    )
    return MeshWithRBFFallback(points)


COMPOSITE_VIEW_PX = 100  # camera window side; well under the source/target shift below
SOURCE_SHIFT_PX = 3000.0  # source = target + shift, like sections far apart in their images (RC2 148-147)


def _shifted_mesh() -> MeshWithRBFFallback:
    """A 3x3 grid, 500 px spacing, whose source points sit SOURCE_SHIFT_PX away from its target points."""
    points = np.array(
        [[i * 500.0, j * 500.0, i * 500.0 + SOURCE_SHIFT_PX, j * 500.0 + SOURCE_SHIFT_PX]
         for i in range(3) for j in range(3)],
        dtype=np.float64,
    )
    return MeshWithRBFFallback(points)


def _camera_settings() -> MagicMock:
    settings = MagicMock()
    settings.ui.zoom_limits.max = 100.0
    settings.ui.zoom_limits.min = 0.01
    return settings


class TestPointYxInCameraView(unittest.TestCase):
    def test_inside_and_outside_bbox(self) -> None:
        camera = MagicMock()
        camera.VisibleImageBoundingBox = nornir_imageregistration.Rectangle.CreateFromBounds(
            (0.0, 0.0, 100.0, 200.0))
        self.assertTrue(point_yx_in_camera_view(np.array([50.0, 100.0]), camera))
        self.assertFalse(point_yx_in_camera_view(np.array([150.0, 50.0]), camera))
        self.assertFalse(point_yx_in_camera_view(np.array([np.nan, 10.0]), camera))


class TestControlPointVisibleInStosViews(unittest.TestCase):
    def test_headless_without_windows_is_visible(self) -> None:
        controller = TransformController(_mesh(4))
        self.assertTrue(control_point_visible_in_stos_views(controller, 0, window_manager=None))

    def test_visible_source_panel_contains_source_point(self) -> None:
        controller = TransformController(_mesh(4))
        source_yx = np.asarray(controller.SourcePoints[1], dtype=np.float64)
        camera = MagicMock()
        camera.VisibleImageBoundingBox = nornir_imageregistration.Rectangle.CreateFromBounds(
            (source_yx[0] - 5.0, source_yx[1] - 5.0, source_yx[0] + 5.0, source_yx[1] + 5.0))
        panel = MagicMock()
        panel.camera = camera
        panel.space = Space.Source
        window = MagicMock()
        window.isVisible.return_value = True
        window.imagepanel = panel
        manager = {ViewType.Source: window}
        self.assertTrue(control_point_visible_in_stos_views(controller, 1, window_manager=manager))
        self.assertFalse(control_point_visible_in_stos_views(controller, 3, window_manager=manager))

    def test_composite_mesh_point_is_tested_in_display_space(self) -> None:
        """A Composite camera centred on a point shows it, though its glyph is in target space."""
        model = _shifted_mesh()
        controller = TransformController(model)
        index = 4  # the centre point
        camera = Camera(controller.SourcePoints[index], scale=1.0, size=(COMPOSITE_VIEW_PX, COMPOSITE_VIEW_PX),
                        settings=_camera_settings())
        panel = MagicMock()
        panel.camera = camera
        panel.space = Space.Source  # the Composite panel reports Source
        window = MagicMock()
        window.isVisible.return_value = True
        window.imagepanel = panel
        manager = {ViewType.Composite: window}
        # The source-space camera box does not hold the target point, so a source-space test would miss it.
        self.assertFalse(point_yx_in_camera_view(np.asarray(controller.TargetPoints[index]), camera))
        self.assertTrue(control_point_visible_in_stos_views(controller, index, window_manager=manager))

    def test_hidden_windows_treat_point_as_visible(self) -> None:
        controller = TransformController(_mesh(4))
        window = MagicMock()
        window.isVisible.return_value = False
        manager = {ViewType.Source: window}
        self.assertTrue(control_point_visible_in_stos_views(controller, 0, window_manager=manager))
