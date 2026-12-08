"""Page Up / Page Down in the Stos Directory table step one transform (pyre/README.txt)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication

from pyre.qt_eventmanager import init_main_thread_dispatcher
from pyre.settings.app import AppSettings
from pyre.stos_manual_paths import BrowseMode, scan_stos_browser_rows
from pyre.ui.windows.stosfilebrowser import StosFileBrowserWindow


def _touch(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("stub")


class TestStosFileBrowserPageKeys(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)
        init_main_thread_dispatcher()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        for section in range(8):
            _touch(os.path.join(self._tmp.name, f"{section + 1}-{section}.stos"))
        browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
        browser._folder = self._tmp.name
        browser._browse_mode = BrowseMode.stos_group
        browser._rows = scan_stos_browser_rows(self._tmp.name, BrowseMode.stos_group)
        browser._populate_list()
        self.loaded: list[int] = []

        def _record_load(index: int) -> None:
            self.loaded.append(index)
            browser._current_index = index
            browser._list_widget.setCurrentCell(index, 0)

        browser._load_stos_at_index = _record_load
        _record_load(3)
        self.loaded.clear()
        self.browser = browser
        self.addCleanup(browser.close)

    def _press_in_table(self, key: Qt.Key) -> None:
        event = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(self.browser._list_widget, event)

    def test_page_down_steps_one_row(self) -> None:
        # Docs walk 2026-12-08: the table jumped a page (3 -> 7) instead of one row.
        self._press_in_table(Qt.Key.Key_PageDown)
        self.assertEqual(self.loaded, [4])
        self.assertEqual(self.browser._list_widget.currentRow(), 4)

    def test_page_up_steps_one_row(self) -> None:
        self._press_in_table(Qt.Key.Key_PageUp)
        self.assertEqual(self.loaded, [2])
        self.assertEqual(self.browser._list_widget.currentRow(), 2)

    def test_page_keys_clamp_at_the_ends(self) -> None:
        for _ in range(6):
            self._press_in_table(Qt.Key.Key_PageDown)
        self.assertEqual(self.loaded[-1], 7)
        self.assertEqual(self.loaded[-2:], [7, 7])


if __name__ == "__main__":
    unittest.main()
