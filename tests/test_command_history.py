"""Ctrl+Z walks back one change per press; Ctrl+Y reapplies undone changes whose result is saved."""

from __future__ import annotations

import unittest

from pyre.state.managers.command_history import CommandHistory


class TestCommandHistory(unittest.TestCase):

    def setUp(self) -> None:
        self.history = CommandHistory()
        self.state = 0
        # Three changes: 0 -> 1 -> 2 -> 3. Each entry saves the state from before its change.
        for before in range(3):
            self.history.SaveState(self._set, before)
            self.state = before + 1

    def _set(self, value: int) -> None:
        self.state = value

    def test_each_undo_goes_one_step_further_back(self) -> None:
        for expected in (2, 1, 0):
            self.history.Undo()
            self.assertEqual(expected, self.state)

    def test_undo_past_the_oldest_entry_changes_nothing(self) -> None:
        for _ in range(5):
            self.history.Undo()
        self.assertEqual(0, self.state)

    def test_redo_reapplies_undone_changes_but_not_the_newest(self) -> None:
        for _ in range(3):
            self.history.Undo()
        self.history.Redo()
        self.assertEqual(1, self.state)
        self.history.Redo()
        self.assertEqual(2, self.state)
        # The newest change's result (3) was never saved.
        self.history.Redo()
        self.assertEqual(2, self.state)

    def test_a_new_change_after_undo_drops_the_undone_entries(self) -> None:
        self.history.Undo()
        self.history.Undo()
        self.assertEqual(1, self.state)
        self.history.SaveState(self._set, self.state)
        self.state = 10
        self.history.Undo()
        self.assertEqual(1, self.state)
        self.history.Undo()
        self.assertEqual(0, self.state)


if __name__ == '__main__':
    unittest.main()
