"""Shift+scroll and Ctrl+scroll change the whole transform, so Ctrl+Z must bring it back.

A stray Shift+scroll shrank a finished mesh to 85% and there was nothing to undo (RC2 148-147, 2026-12-24).
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from nornir_imageregistration.transforms import (
    CenteredSimilarity2DTransform,
    MeshWithRBFFallback,
)
from PyQt6.QtCore import Qt
from pyre.commands import navigationcommandbase
from pyre.commands.defaulttransformcommand import DefaultTransformCommand
from pyre.commands.navigationcommandbase import (
    WHEEL_GESTURE_GAP_S,
    NavigationCommandBase,
)
from pyre.controllers.transformcontroller import TransformController
from pyre.interfaces.viewtype import ViewType
from pyre.selection_event_data import PointPair
from pyre.space import Space
from pyre.state.managers.command_history import CommandHistory

CURSOR = np.array([40.0, 60.0])
CLOCK_START_S = 1000.0


def _mesh() -> MeshWithRBFFallback:
    source = np.random.default_rng(5).uniform(0, 100, (12, 2))
    return MeshWithRBFFallback(np.hstack((source + 7.0, source)))


class TestWheelTransformUndo(unittest.TestCase):

    def setUp(self) -> None:
        self.history = CommandHistory()
        self.now = CLOCK_START_S
        self.enterContext(patch.object(NavigationCommandBase, '_last_wheel_edit_s', -np.inf))
        self.enterContext(patch.object(navigationcommandbase.time, 'monotonic', lambda: self.now))

    def _command(self, model: object, view: ViewType) -> DefaultTransformCommand:
        command = object.__new__(DefaultTransformCommand)
        command._transform_controller = TransformController(model)  # type: ignore[arg-type]
        command._history_manager = self.history
        command._camera = MagicMock()
        command._parent = MagicMock()
        command._parent.size.return_value.width.return_value = 0  # Keep the mock camera's window size.
        command._space = Space.Target if view == ViewType.Target else Space.Source
        command._view_type = lambda: view  # type: ignore[method-assign]
        command.get_world_positions = lambda _event: PointPair(source=CURSOR, target=CURSOR)  # type: ignore[method-assign]
        command._adjust_camera_lookat_for_cursor = MagicMock()  # type: ignore[method-assign]
        return command

    def _scroll(self, command: DefaultTransformCommand, modifier: Qt.KeyboardModifier) -> None:
        with patch.object(navigationcommandbase, 'wheel_keyboard_modifiers', return_value=modifier), \
                patch.object(navigationcommandbase, 'wheel_scroll_steps', return_value=1.0):
            command.on_mouse_scroll(MagicMock())

    def test_one_undo_reverts_a_whole_scale_gesture_on_a_mesh(self) -> None:
        command = self._command(_mesh(), ViewType.Composite)
        controller = command._transform_controller
        before = controller.copy_points()
        for _ in range(3):
            self._scroll(command, Qt.KeyboardModifier.ShiftModifier)
            self.now += WHEEL_GESTURE_GAP_S / 2
        self.assertFalse(np.allclose(controller.copy_points(), before))
        self.assertEqual(1, len(self.history.History))
        self.history.Undo()
        np.testing.assert_allclose(controller.copy_points(), before)

    def test_a_pause_starts_a_new_undo_step(self) -> None:
        command = self._command(_mesh(), ViewType.Composite)
        self._scroll(command, Qt.KeyboardModifier.ShiftModifier)
        after_first = command._transform_controller.copy_points()
        self.now += WHEEL_GESTURE_GAP_S * 2
        self._scroll(command, Qt.KeyboardModifier.ShiftModifier)
        self.history.Undo()
        np.testing.assert_allclose(command._transform_controller.copy_points(), after_first)

    def test_rotating_a_rigid_transform_is_undone(self) -> None:
        model = CenteredSimilarity2DTransform((3.0, 4.0), (50.0, 50.0), angle=0.1)
        command = self._command(model, ViewType.Composite)
        self._scroll(command, Qt.KeyboardModifier.ControlModifier)
        self.assertNotAlmostEqual(0.1, command._transform_controller.TransformModel.angle)
        self.history.Undo()
        self.assertAlmostEqual(0.1, command._transform_controller.TransformModel.angle)

    def test_plain_zoom_adds_no_undo_step(self) -> None:
        command = self._command(_mesh(), ViewType.Composite)
        command._bounds = MagicMock(Width=100.0, Height=100.0)
        command._camera.scale = 1.0
        command._height = 100
        command.GetCorrectedMousePosition = lambda *_: (0.0, 0.0)  # type: ignore[method-assign]
        self._scroll(command, Qt.KeyboardModifier.NoModifier)
        self.assertEqual([], self.history.History)


if __name__ == '__main__':
    unittest.main()
