"""Tests for the opt-in colour-blind display (``UISettings.colorblind_display``).

With the setting off, control points and mesh lines must draw exactly as before (yellow
glyph texture array, yellow mesh lines). With it on, the control point view must switch to the
white/black glyph array and mesh lines to white.
"""

from __future__ import annotations

import inspect
import os
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

import pyre.resources
from pyre import display_palette
from pyre.display_palette import (
    IDLE_FILL_COLORBLIND,
    IDLE_OUTLINE_COLORBLIND,
    MESH_LINE_COLOR_DEFAULT,
    colorblind_display_enabled,
    colorblind_point_glyphs,
    mesh_line_color,
    point_glyph_masks,
)
from pyre.gl_engine.draw_helpers import DrawTriangles
from pyre.resource_paths import ResourcePath
from pyre.resources.point_textures import PointTextures
from pyre.settings.app import AppSettings
from pyre.views.transformcontrollerview import TransformControllerView

_DEFAULT_ARRAY = 101
_COLORBLIND_ARRAY = 202


def _load_glyph(name: str) -> np.ndarray:
    """Load a glyph PNG from pyre/resources as RGBA uint8."""
    return np.asarray(Image.open(os.path.join(ResourcePath(), name)).convert("RGBA"), dtype=np.uint8)


class _FakeControlPointView:
    """Records the texture array the control point view would draw with."""

    def __init__(self) -> None:
        self.points = np.zeros((2, 4), dtype=np.float32)
        self.texture = _DEFAULT_ARRAY
        self.drawn_with: int | None = None

    def draw(self, *args: object, **kwargs: object) -> None:
        """Remember the texture bound at draw time."""
        self.drawn_with = self.texture


class ColorblindDisplayTests(unittest.TestCase):
    """The colour-blind display switches colours only when turned on."""

    def setUp(self) -> None:
        self._saved = (PointTextures._PointTextures__point_array,  # type: ignore[attr-defined]
                       PointTextures._PointTextures__colorblind_point_array)  # type: ignore[attr-defined]
        PointTextures._PointTextures__point_array = _DEFAULT_ARRAY  # type: ignore[attr-defined]
        PointTextures._PointTextures__colorblind_point_array = _COLORBLIND_ARRAY  # type: ignore[attr-defined]

    def tearDown(self) -> None:
        (PointTextures._PointTextures__point_array,  # type: ignore[attr-defined]
         PointTextures._PointTextures__colorblind_point_array) = self._saved  # type: ignore[attr-defined]

    def _draw_control_points(self, settings: object) -> int | None:
        """Run TransformControllerView.draw with fakes; return the texture array it drew with."""
        view = TransformControllerView.__new__(TransformControllerView)
        fake = _FakeControlPointView()
        view._controlpoint_view = fake  # type: ignore[assignment]
        view._transform_controller = SimpleNamespace(points=fake.points)  # type: ignore[assignment]
        view._apply_selection_texture = lambda blink_phase: None  # type: ignore[method-assign]
        view._settings = settings  # type: ignore[assignment]
        view.draw(np.eye(4, dtype=np.float32), tween=0.0, scale_factor=1.0)
        return fake.drawn_with

    def test_setting_is_off_by_default(self) -> None:
        self.assertFalse(AppSettings().ui.colorblind_display)
        self.assertFalse(colorblind_display_enabled(AppSettings()))
        self.assertFalse(colorblind_display_enabled(object()))

    def test_control_points_switch_texture_only_in_mode(self) -> None:
        settings = AppSettings()
        self.assertEqual(self._draw_control_points(settings), _DEFAULT_ARRAY)
        settings.ui.colorblind_display = True
        self.assertEqual(self._draw_control_points(settings), _COLORBLIND_ARRAY)
        settings.ui.colorblind_display = False
        self.assertEqual(self._draw_control_points(settings), _DEFAULT_ARRAY)

    def test_unwired_settings_draw_default(self) -> None:
        self.assertEqual(self._draw_control_points(object()), _DEFAULT_ARRAY)
        self.assertEqual(pyre.resources.pointtextures.point_array_for(False), _DEFAULT_ARRAY)

    def test_mesh_line_colour_default_unchanged(self) -> None:
        self.assertEqual(MESH_LINE_COLOR_DEFAULT, (1.0, 1.0, 0.0, 1.0))
        self.assertEqual(mesh_line_color(False), (1.0, 1.0, 0.0, 1.0))
        self.assertEqual(inspect.signature(DrawTriangles).parameters["color"].default, (1.0, 1.0, 0.0, 1.0))
        self.assertEqual(mesh_line_color(True), display_palette.MESH_LINE_COLOR_COLORBLIND)
        self.assertNotEqual(mesh_line_color(True), mesh_line_color(False))

    def test_colorblind_glyphs_recolour_ring_and_outline(self) -> None:
        idle = _load_glyph("Point.png")
        selected = _load_glyph("SelectedPoint.png")
        idle_before = idle.copy()
        cb_idle, cb_selected = colorblind_point_glyphs(idle, selected)

        np.testing.assert_array_equal(idle, idle_before)  # default glyph untouched
        fill, outline, _ = point_glyph_masks(idle)
        self.assertGreater(int(fill.sum()), 1000)
        self.assertGreater(int(outline.sum()), 500)
        # The default ring is yellow; the colour-blind ring is opaque white, outline black.
        self.assertTrue(np.all(idle[fill, 2] < 100))
        solid = fill & (idle[..., 3] == 168)
        self.assertTrue(np.all(cb_idle[solid, :3] == IDLE_FILL_COLORBLIND))
        self.assertTrue(np.all(cb_idle[solid, 3] == 255))
        self.assertTrue(np.all(cb_idle[outline, :3] == IDLE_OUTLINE_COLORBLIND))
        # Selected glyph stays distinct from idle.
        self.assertFalse(np.array_equal(cb_idle[solid, :3], cb_selected[solid, :3]))
        # Transparent pixels stay transparent.
        np.testing.assert_array_equal(cb_idle[..., 3][idle[..., 3] == 0], 0)


if __name__ == "__main__":
    unittest.main()
