"""Tests for StosFileBrowserWindow list navigation helpers."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

from PyQt6.QtCore import Qt, QKeyCombination, QPointF
from PyQt6.QtGui import QKeySequence, QMouseEvent
from PyQt6.QtWidgets import QAbstractItemView, QApplication, QMessageBox

from pyre.qt_eventmanager import init_main_thread_dispatcher
from pyre.settings.app import AppSettings
from pyre.stos_manual_paths import BrowseMode, StosBrowserRow
from pyre.ui.windows.stosfilebrowser import (
    NAV_SHORTCUT_DELTAS,
    StosBrowserMouseNavigationFilter,
    StosFileBrowserWindow,
)


def _make_rows(count: int) -> list[StosBrowserRow]:
    return [
        StosBrowserRow(
            basename=f"section_{i}.stos",
            auto_path=f"/tmp/section_{i}.stos",
            manual_path=None,
        )
        for i in range(count)
    ]


def _touch(path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("stub")


class TestStosFileBrowserNavigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)
        init_main_thread_dispatcher()

    def _browser_with_rows(self, count: int, current_index: int) -> StosFileBrowserWindow:
        browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
        browser._folder = "/tmp/stos_group"
        browser._browse_mode = BrowseMode.stos_group
        browser._rows = _make_rows(count)
        browser._current_index = current_index
        return browser

    def test_navigate_by_delta_steps_and_clamps(self) -> None:
        browser = self._browser_with_rows(5, current_index=2)
        loaded: list[int] = []
        browser._load_stos_at_index = MagicMock(side_effect=lambda i: loaded.append(i))

        browser.navigate_by_delta(+1)
        browser.navigate_by_delta(-1)
        browser.navigate_by_delta(-10)
        browser.navigate_by_delta(+10)

        self.assertEqual(loaded, [3, 1, 0, 4])

    def test_navigate_by_delta_noop_without_folder(self) -> None:
        browser = self._browser_with_rows(3, current_index=1)
        browser._folder = None
        browser._load_stos_at_index = MagicMock()

        browser.navigate_by_delta(+1)

        browser._load_stos_at_index.assert_not_called()

    def test_navigate_by_delta_noop_without_rows(self) -> None:
        browser = self._browser_with_rows(0, current_index=-1)
        browser._load_stos_at_index = MagicMock()

        browser.navigate_by_delta(+1)

        browser._load_stos_at_index.assert_not_called()

    def test_navigation_shortcuts_registered(self) -> None:
        browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
        self.assertEqual(len(browser._nav_shortcuts), len(NAV_SHORTCUT_DELTAS))
        for shortcut in browser._nav_shortcuts:
            self.assertEqual(shortcut.context(), Qt.ShortcutContext.ApplicationShortcut)

    def test_navigation_key_mapping_windows_us_layout(self) -> None:
        """Each key press matches exactly one binding, with the delta James chose (q001251).

        Candidates mimic Qt's Windows key mapper (QWindowsKeyMapper::possibleKeys) on a US
        layout: the unshifted key plus held modifiers, then the shifted character with Shift
        consumed. QShortcutMap retries without KeypadModifier when nothing matched.
        """
        mod = Qt.KeyboardModifier
        key = Qt.Key
        bound: dict[QKeyCombination, int] = {}
        for sequence, delta in NAV_SHORTCUT_DELTAS:
            parsed = QKeySequence(sequence)
            self.assertEqual(parsed.count(), 1, sequence)
            self.assertNotIn(parsed[0], bound, sequence)
            bound[parsed[0]] = delta

        def resolve(candidates: list[QKeyCombination]) -> list[int]:
            hits = [bound[c] for c in candidates if c in bound]
            if not hits:
                stripped = [QKeyCombination(c.keyboardModifiers() & ~mod.KeypadModifier, c.key())
                            for c in candidates]
                hits = [bound[c] for c in stripped if c in bound]
            return hits

        def combo(modifiers: Qt.KeyboardModifier, k: Qt.Key) -> QKeyCombination:
            return QKeyCombination(modifiers, k)

        presses: dict[str, tuple[list[QKeyCombination], int]] = {
            "=": ([combo(mod.NoModifier, key.Key_Equal)], -1),
            "Shift+= (main +)": ([combo(mod.ShiftModifier, key.Key_Equal),
                                  combo(mod.NoModifier, key.Key_Plus)], -10),
            "-": ([combo(mod.NoModifier, key.Key_Minus)], +1),
            "Shift+-": ([combo(mod.ShiftModifier, key.Key_Minus),
                         combo(mod.NoModifier, key.Key_Underscore)], +10),
            "keypad +": ([combo(mod.KeypadModifier, key.Key_Plus)], -1),
            "Shift+keypad +": ([combo(mod.ShiftModifier | mod.KeypadModifier, key.Key_Plus)], -10),
            "keypad -": ([combo(mod.KeypadModifier, key.Key_Minus)], +1),
            "Shift+keypad -": ([combo(mod.ShiftModifier | mod.KeypadModifier, key.Key_Minus)], +10),
        }
        for name, (candidates, expected) in presses.items():
            with self.subTest(press=name):
                self.assertEqual(resolve(candidates), [expected])

    def _mouse_button_press(self, button: Qt.MouseButton) -> QMouseEvent:
        return QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(0.0, 0.0),
            QPointF(0.0, 0.0),
            QPointF(0.0, 0.0),
            button,
            button,
            Qt.KeyboardModifier.NoModifier,
        )

    def test_mouse_back_forward_navigate_when_folder_loaded(self) -> None:
        browser = self._browser_with_rows(4, current_index=1)
        loaded: list[int] = []
        browser._load_stos_at_index = MagicMock(side_effect=lambda i: loaded.append(i))
        event_filter = StosBrowserMouseNavigationFilter(browser)

        handled_back = event_filter.eventFilter(browser, self._mouse_button_press(Qt.MouseButton.BackButton))
        handled_forward = event_filter.eventFilter(browser, self._mouse_button_press(Qt.MouseButton.ForwardButton))

        self.assertTrue(handled_back)
        self.assertTrue(handled_forward)
        self.assertEqual(loaded, [0, 2])

    def test_mouse_back_forward_ignored_without_folder(self) -> None:
        browser = self._browser_with_rows(4, current_index=1)
        browser._folder = None
        browser._load_stos_at_index = MagicMock()
        event_filter = StosBrowserMouseNavigationFilter(browser)

        handled = event_filter.eventFilter(browser, self._mouse_button_press(Qt.MouseButton.BackButton))

        self.assertFalse(handled)
        browser._load_stos_at_index.assert_not_called()

    def test_delete_automatic_confirm_defaults_to_no(self) -> None:
        """A stray Delete + Enter (or Escape) must not delete the automatic STOS file."""
        browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
        box = browser._delete_automatic_message_box("Delete?")
        no_button = box.button(QMessageBox.StandardButton.No)
        self.assertIs(box.defaultButton(), no_button)
        self.assertIs(box.escapeButton(), no_button)

    def test_refresh_button_disabled_until_folder_applied(self) -> None:
        browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
        self.assertFalse(browser._refresh_btn.isEnabled())
        with tempfile.TemporaryDirectory() as tmp:
            _touch(os.path.join(tmp, "a.stos"))
            browser._apply_folder(tmp, persist=False, confirm_manual=False)
            browser.wait_for_scan_idle()
            self.assertTrue(browser._refresh_btn.isEnabled())

    def test_rescan_picks_up_new_files_and_keeps_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = os.path.join(tmp, "a.stos")
            second = os.path.join(tmp, "b.stos")
            _touch(first)
            browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
            browser._apply_folder(tmp, persist=False, confirm_manual=False)
            browser.wait_for_scan_idle()
            self.assertEqual(len(browser._rows), 1)
            browser._current_index = 0
            browser._set_current_row(0)

            _touch(second)
            browser.rescan()
            browser.wait_for_scan_idle()

            self.assertEqual(len(browser._rows), 2)
            self.assertEqual(browser._rows[browser._current_index].basename, "a.stos")
            self.assertEqual(browser._list_widget.rowCount(), 2)

    def test_set_current_row_keeps_visible_item_in_place(self) -> None:
        """Selecting an already-visible row must not recenter the table."""
        browser = self._browser_with_rows(40, current_index=0)
        browser._populate_list()
        browser.resize(380, 280)
        browser.show()
        self._app.processEvents()
        table = browser._list_widget
        top_item = table.item(18, 0)
        self.assertIsNotNone(top_item)
        assert top_item is not None
        table.scrollToItem(top_item, QAbstractItemView.ScrollHint.PositionAtTop)
        self._app.processEvents()
        before = table.verticalScrollBar().value()
        self.assertGreater(before, 0)
        browser._set_current_row(18)
        self._app.processEvents()
        self.assertEqual(table.verticalScrollBar().value(), before)

    def test_load_stos_path_does_not_recenter_visible_row(self) -> None:
        """Double-click load must leave a visible row at the same scroll offset."""
        browser = self._browser_with_rows(40, current_index=0)
        browser._populate_list()
        browser.resize(380, 280)
        browser.show()
        self._app.processEvents()
        table = browser._list_widget
        top_item = table.item(18, 0)
        self.assertIsNotNone(top_item)
        assert top_item is not None
        table.scrollToItem(top_item, QAbstractItemView.ScrollHint.PositionAtTop)
        self._app.processEvents()
        before = table.verticalScrollBar().value()
        browser._load_stos_path("/tmp/section_18.stos", 18, browser_basename="section_18.stos")
        self._app.processEvents()
        self.assertEqual(table.verticalScrollBar().value(), before)


if __name__ == "__main__":
    unittest.main()
