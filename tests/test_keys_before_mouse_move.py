"""Keys work in a STOS panel before the mouse has moved over any panel (Docs walk 2026-12-08).

DefaultTransformCommand.on_key_down read the mouse-position history with ``[]`` and raised
``KeyError: <Space.Source: 0>`` until a mouse move filled it, so every key (Tab, Space,
Delete, WASD...) did nothing.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PyQt6.QtCore import Qt

from nornir_imageregistration.transforms import Rigid

from pyre.commands.defaulttransformcommand import DefaultTransformCommand
from pyre.controllers.transformcontroller import TransformController
from pyre.interfaces.viewtype import ViewType
from pyre.space import Space
from pyre.state.managers.mouse_position_history_manager import MousePositionHistoryManager


def _key_event(key: Qt.Key) -> MagicMock:
    event = MagicMock()
    event.key.return_value = key
    event.isAutoRepeat.return_value = False
    event.modifiers.return_value = Qt.KeyboardModifier.NoModifier
    return event


class TestKeysBeforeMouseMove(unittest.TestCase):
    def _command(self, history: MousePositionHistoryManager) -> DefaultTransformCommand:
        """Build the command without Qt/DI, hosted in a Composite STOS panel."""
        cmd = object.__new__(DefaultTransformCommand)
        cmd._transform_controller = TransformController(
            Rigid(target_offset=(10.0, 20.0), source_rotation_center=(0.0, 0.0), angle=0.0))
        cmd._space = Space.Source
        cmd._mouse_position_history = history
        cmd._selection_event_history = {}
        cmd._parent = MagicMock()
        cmd._camera = MagicMock()
        cmd._selected_points = set()
        panel = MagicMock()
        panel.view_type = ViewType.Composite
        cmd._stos_image_panel = lambda: panel  # type: ignore[method-assign]
        cmd._view_type = lambda: ViewType.Composite  # type: ignore[method-assign]
        return cmd

    def test_point_pair_is_nan_before_any_mouse_move(self) -> None:
        cmd = self._command(MousePositionHistoryManager())
        pair = cmd._last_mouse_point_pair()
        self.assertTrue(np.all(np.isnan(pair.source)))
        self.assertTrue(np.all(np.isnan(pair.target)))

    def test_point_pair_uses_recorded_positions(self) -> None:
        history = MousePositionHistoryManager()
        history[Space.Source] = np.array([1.0, 2.0])
        cmd = self._command(history)
        pair = cmd._last_mouse_point_pair()
        np.testing.assert_allclose(pair.source, [1.0, 2.0])
        self.assertTrue(np.all(np.isnan(pair.target)))

    def test_key_dispatches_before_any_mouse_move(self) -> None:
        cmd = self._command(MousePositionHistoryManager())
        with patch.object(cmd, "_dispatch_selection_event", return_value=False) as dispatch:
            cmd.on_key_down(_key_event(Qt.Key.Key_L))
            cmd.on_key_up(_key_event(Qt.Key.Key_L))
        self.assertEqual(dispatch.call_count, 2)
        position = dispatch.call_args_list[0].args[0].position
        self.assertTrue(np.all(np.isnan(position)))

    def test_tab_does_not_change_view_mode(self) -> None:
        """Tab was removed (James, q001268): NextViewMode flips a flag nothing draws from."""
        cmd = self._command(MousePositionHistoryManager())
        with patch.object(cmd, "_dispatch_selection_event", return_value=False), \
                patch.object(cmd._transform_controller, "NextViewMode") as next_view_mode:
            cmd.on_key_down(_key_event(Qt.Key.Key_Tab))
            cmd.on_key_up(_key_event(Qt.Key.Key_Tab))
        next_view_mode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
