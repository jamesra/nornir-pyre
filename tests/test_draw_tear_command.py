"""Tear lines are placed click by click; they end on their last vertex or on an existing tear, and can fork from one."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from nornir_imageregistration.transforms import MeshWithRBFFallback
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QKeyEvent

import pyre
from pyre.commands.navigationcommandbase import DRAG_THRESHOLD_PX, NavigationCommandBase
from pyre.commands.stos.drawtearcommand import DrawTearCommand
from pyre.controllers.transformcontroller import TransformController
from pyre.interfaces.viewtype import ViewType
from pyre.mesh_display import PICK_TOLERANCE_PX
from pyre.space import Space

Point = tuple[float, float]
TARGET_SHIFT_PX = 100.0  # target = source + shift
A, B, C, D, E = (10.0, 10.0), (10.0, 110.0), (110.0, 110.0), (90.0, 60.0), (60.0, 60.0)
NEAR = PICK_TOLERANCE_PX / 2  # Within reach at one screen px per image px.


class TestDrawTearCommand(unittest.TestCase):

    def setUp(self) -> None:
        source = np.random.default_rng(1).uniform(0, 200, (30, 2))
        self.controller = TransformController(MeshWithRBFFallback(np.hstack((source + TARGET_SHIFT_PX, source))))

    def _command(self, view: ViewType = ViewType.Source) -> DrawTearCommand:
        command = object.__new__(DrawTearCommand)
        command._transform_controller = self.controller
        command._space = Space.Target if view == ViewType.Target else Space.Source
        command._view_type = lambda: view  # type: ignore[method-assign]
        command._camera = MagicMock(scale=1.0)
        command._line, command._joins, command._cursor = [], [], None
        command._left_pressed, command._right_press = False, None
        command._parent = MagicMock()
        command.unsubscribe_to_parent = MagicMock()  # type: ignore[method-assign]
        command._command_completed_callbacks = []
        command._status = pyre.CommandStatus.Active
        return command

    def _draw(self, *points: Point, view: ViewType = ViewType.Source) -> DrawTearCommand:
        command = self._command(view)
        for point in points:
            self.assertEqual(pyre.CommandStatus.Active, command.status, "ended before the last click")
            command.click(np.array(point))
        return command

    def _tears(self) -> list[list[Point]]:
        return [[tuple(p) for p in tear.points.tolist()] for tear in self.controller.mesh_display.tears]

    def test_each_click_adds_a_vertex_and_the_last_one_ends_the_line(self) -> None:
        unfinished = self._draw(A, B, C)
        self.assertEqual(([], pyre.CommandStatus.Active), (self._tears(), unfinished.status))
        self.assertEqual(pyre.CommandStatus.Completed, self._draw(A, B, C, (C[0] + NEAR, C[1])).status)
        self.assertEqual([[A, B, C]], self._tears())

    def test_ending_on_a_vertex_of_another_tear_joins_it_without_adding_one(self) -> None:
        self._draw(A, B, C, C)
        self.assertEqual(pyre.CommandStatus.Completed, self._draw(D, E, (B[0] + NEAR, B[1] - NEAR)).status)
        self.assertEqual([[A, B, C], [D, E, B]], self._tears())

    def test_ending_on_another_tear_between_vertices_gives_it_a_vertex(self) -> None:
        self._draw(A, B, C, C)
        self.assertEqual(pyre.CommandStatus.Completed, self._draw(D, E, (A[0] + NEAR, 60.0)).status)
        joint = (A[0], 60.0)
        self.assertEqual([[A, joint, B, C], [D, E, joint]], self._tears())

    def test_a_first_click_on_a_tear_forks_it(self) -> None:
        self._draw(A, B, B)
        self._draw((B[0], B[1] + NEAR), C, C)
        self.assertEqual([[A, B], [B, C]], self._tears())
        joint = (A[0], 50.0)
        self._draw((A[0] - NEAR, 50.0), D, D)
        self.assertEqual([[A, joint, B], [B, C], [joint, D]], self._tears())

    def test_one_line_can_meet_the_same_segment_twice(self) -> None:
        self._draw(A, B, B)
        first, second = (A[0], 40.0), (A[0], 80.0)
        self._draw(first, E, second)
        self.assertEqual([[A, first, second, B], [first, E, second]], self._tears())

    def test_a_line_can_close_on_its_own_vertex(self) -> None:
        self.assertEqual(pyre.CommandStatus.Completed, self._draw(A, B, C, A).status)
        self.assertEqual([[A, B, C, A]], self._tears())

    def test_joining_a_tear_drawn_in_the_other_space(self) -> None:
        self._draw(A, B, B)  # On the source image.
        shown = (A[0] + TARGET_SHIFT_PX, 60.0 + TARGET_SHIFT_PX)
        self._draw((180.0, 180.0), shown, view=ViewType.Composite)
        source_tear, target_tear = self.controller.mesh_display.tears
        self.assertEqual((Space.Source, Space.Target), (source_tear.space, target_tear.space))
        np.testing.assert_allclose(source_tear.points, [A, (A[0], 60.0), B], atol=0.02)
        np.testing.assert_allclose(target_tear.points[-1], shown, atol=0.02)

    def test_a_single_vertex_leaves_no_tear(self) -> None:
        self.assertEqual(pyre.CommandStatus.Completed, self._draw(A, A).status)
        self.assertEqual([], self._tears())

    def test_escape_drops_the_line_and_any_vertex_it_would_have_added(self) -> None:
        self._draw(A, B, B)
        command = self._draw((A[0], 50.0), D)
        command.on_key_down(MagicMock(spec=QKeyEvent, key=lambda: Qt.Key.Key_Escape))
        self.assertEqual(pyre.CommandStatus.Completed, command.status)
        self.assertEqual([[A, B]], self._tears())

    def _right_click(self, command: DrawTearCommand, moved: float = 0.0) -> None:
        event = MagicMock()
        event.button.return_value = Qt.MouseButton.RightButton
        event.position.return_value = QPointF(50.0, 50.0)
        command.on_mouse_press(event)
        event.position.return_value = QPointF(50.0 + moved, 50.0)
        with patch.object(NavigationCommandBase, 'on_mouse_motion') as pan:
            command.on_mouse_motion(event)
        self.assertEqual(moved >= DRAG_THRESHOLD_PX, pan.called)
        command.on_mouse_release(event)

    def test_right_click_erases_vertices_one_by_one_then_cancels(self) -> None:
        command = self._draw(A, B, C)
        for left in ([A, B], [A]):
            self._right_click(command)
            self.assertEqual(left, [tuple(p) for p in command.preview.vertices.tolist()])
            self.assertEqual(pyre.CommandStatus.Active, command.status)
        self._right_click(command)
        self.assertEqual((pyre.CommandStatus.Completed, []), (command.status, self._tears()))

    def test_right_drag_pans_and_keeps_the_vertices(self) -> None:
        command = self._draw(A, B)
        self._right_click(command, moved=DRAG_THRESHOLD_PX * 4)
        self.assertEqual(2, len(command.preview.vertices))

    def test_the_preview_snaps_to_vertices_and_marks_new_ones(self) -> None:
        self._draw(A, B, B)
        command = self._draw(D)
        for cursor, tip, snapped, adds_vertex in (
                ((70.0, 70.0), (70.0, 70.0), False, False),
                ((B[0] + NEAR, B[1]), B, True, False),
                ((A[0] + NEAR, 60.0), (A[0], 60.0), True, True)):
            command._cursor = np.array(cursor)
            preview = command.preview
            self.assertEqual((tip, snapped, adds_vertex),
                             (tuple(preview.tip.tolist()), preview.snapped, preview.adds_vertex))  # type: ignore[union-attr]
        command._cursor = np.array(D)
        self.assertIsNone(command.preview.tip)


if __name__ == '__main__':
    unittest.main()
