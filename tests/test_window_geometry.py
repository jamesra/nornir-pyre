"""Tests for window geometry persistence helpers."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

from PyQt6.QtCore import QRect
from PyQt6.QtWidgets import QApplication, QMainWindow

from pyre.settings.app import AppSettings, UISettings, WindowGeometry
from pyre.ui.window_geometry import (
    STOS_BROWSER_KEY,
    STOS_WINDOW_KEYS,
    apply_frame_geometry_to_widget,
    apply_saved_browser_geometry,
    apply_saved_window_geometry,
    browser_visible_last_session,
    capture_window_geometry,
    clamp_frame_geometry,
    is_geometry_valid,
)


def _screen(available: QRect) -> MagicMock:
    screen = MagicMock()
    screen.availableGeometry.return_value = available
    return screen


class TestIsGeometryValid(unittest.TestCase):
    def test_accepts_on_screen_rect(self) -> None:
        geom = WindowGeometry(x=100, y=100, width=800, height=600)
        screens = [_screen(QRect(0, 0, 1920, 1080))]
        self.assertTrue(is_geometry_valid(geom, screens))

    def test_rejects_fully_off_screen(self) -> None:
        geom = WindowGeometry(x=5000, y=5000, width=800, height=600)
        screens = [_screen(QRect(0, 0, 1920, 1080))]
        self.assertFalse(is_geometry_valid(geom, screens))

    def test_rejects_title_bar_above_work_area(self) -> None:
        geom = WindowGeometry(x=339, y=-30, width=1260, height=1077)
        screens = [_screen(QRect(0, 0, 1920, 1080))]
        self.assertFalse(is_geometry_valid(geom, screens))

    def test_rejects_tiny_size(self) -> None:
        geom = WindowGeometry(x=0, y=0, width=50, height=50)
        screens = [_screen(QRect(0, 0, 1920, 1080))]
        self.assertFalse(is_geometry_valid(geom, screens))


class TestClampFrameGeometry(unittest.TestCase):
    def test_clamps_negative_y_to_work_area_top(self) -> None:
        geom = WindowGeometry(x=100, y=-30, width=800, height=600)
        screens = [_screen(QRect(0, 0, 1920, 1080))]
        clamped = clamp_frame_geometry(geom, screens)
        self.assertEqual(clamped.y, 0)


class TestCaptureWindowGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    @staticmethod
    def _stos_windows() -> tuple[dict[str, QMainWindow], MagicMock]:
        """Show one window per STOS key and return them with a window manager mock."""
        windows: dict[str, QMainWindow] = {}
        for key in STOS_WINDOW_KEYS:
            win = QMainWindow()
            win.setGeometry(10 + len(windows) * 20, 20, 400, 300)
            win.show()
            windows[key] = win
        window_manager = MagicMock()
        window_manager.__contains__ = lambda _self, key: (
            (key.value if hasattr(key, "value") else key) in windows
        )
        window_manager.__getitem__ = lambda _self, key: windows[
            key.value if hasattr(key, "value") else key
        ]
        return windows, window_manager

    def test_capture_remembers_a_browser_not_opened_this_session_as_closed(self) -> None:
        previous = WindowGeometry(x=5, y=6, width=350, height=600, visible=True)
        settings = AppSettings(ui=UISettings(window_geometry={STOS_BROWSER_KEY: previous}))
        _windows, window_manager = self._stos_windows()

        with patch("pyre.ui.windows.stoswindow.StosWindow._folder_browser", None):
            capture_window_geometry(settings, window_manager)

        saved = settings.ui.window_geometry[STOS_BROWSER_KEY]
        self.assertFalse(saved.visible)
        self.assertEqual((saved.x, saved.y, saved.width, saved.height), (5, 6, 350, 600))

    def test_capture_records_a_closed_browser_as_not_visible(self) -> None:
        settings = AppSettings(ui=UISettings())
        _windows, window_manager = self._stos_windows()
        browser = QMainWindow()
        browser.setGeometry(30, 40, 350, 600)

        with patch("pyre.ui.windows.stoswindow.StosWindow._folder_browser", browser):
            capture_window_geometry(settings, window_manager)

        self.assertFalse(settings.ui.window_geometry[STOS_BROWSER_KEY].visible)

    def test_capture_uses_browser_visibility_recorded_when_exit_began(self) -> None:
        """Quitting hides the browser before aboutToQuit; onExit's record wins."""
        settings = AppSettings(ui=UISettings())
        _windows, window_manager = self._stos_windows()
        browser = QMainWindow()
        browser.setGeometry(30, 40, 350, 600)

        with patch("pyre.ui.windows.stoswindow.StosWindow._folder_browser", browser), \
                patch("pyre.ui.windows.stoswindow.StosWindow._folder_browser_visible_at_exit", True):
            capture_window_geometry(settings, window_manager)

        self.assertTrue(settings.ui.window_geometry[STOS_BROWSER_KEY].visible)

    def test_capture_writes_stos_window_keys(self) -> None:
        settings = AppSettings(ui=UISettings())
        windows, window_manager = self._stos_windows()

        with patch("pyre.ui.windows.stoswindow.StosWindow._folder_browser", None):
            capture_window_geometry(settings, window_manager)

        self.assertEqual(set(settings.ui.window_geometry.keys()), set(STOS_WINDOW_KEYS))
        self.assertEqual(
            settings.ui.window_geometry["Source"].width,
            windows["Source"].frameGeometry().width(),
        )


class TestApplySavedWindowGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def test_apply_returns_false_when_empty(self) -> None:
        settings = AppSettings(ui=UISettings())
        window_manager = MagicMock()
        self.assertFalse(apply_saved_window_geometry(settings, window_manager))

    @patch("PyQt6.QtGui.QGuiApplication")
    def test_apply_sets_frame_geometry_and_always_shows_windows(self, mock_qgui: MagicMock) -> None:
        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        saved = {
            key: WindowGeometry(x=100, y=100, width=800, height=600, visible=(key != "Source"))
            for key in STOS_WINDOW_KEYS
        }
        settings = AppSettings(ui=UISettings(window_geometry=saved))
        windows: dict[str, MagicMock] = {
            key: MagicMock(spec=QMainWindow) for key in STOS_WINDOW_KEYS
        }
        window_manager = MagicMock()
        window_manager.__getitem__ = lambda _self, key: windows[key]

        self.assertTrue(apply_saved_window_geometry(settings, window_manager))
        for key in STOS_WINDOW_KEYS:
            windows[key].setGeometry.assert_called_once()
            windows[key].setVisible.assert_called_once_with(True)

    @patch("PyQt6.QtGui.QGuiApplication")
    def test_apply_returns_false_when_title_bar_off_screen(self, mock_qgui: MagicMock) -> None:
        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        saved = {
            key: WindowGeometry(x=100, y=-30, width=800, height=600)
            for key in STOS_WINDOW_KEYS
        }
        settings = AppSettings(ui=UISettings(window_geometry=saved))
        window_manager = MagicMock()
        self.assertFalse(apply_saved_window_geometry(settings, window_manager))


class TestApplyFrameGeometryToWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def test_clamps_negative_y_on_apply(self) -> None:
        widget = QMainWindow()
        widget.show()
        screens = [_screen(QRect(0, 0, 1920, 1080))]
        apply_frame_geometry_to_widget(widget, 100, -30, 800, 600, screens=screens)
        QApplication.processEvents()
        frame = widget.frameGeometry()
        self.assertGreaterEqual(frame.y(), 0)


class TestApplySavedBrowserGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    @patch("PyQt6.QtGui.QGuiApplication")
    def test_apply_browser_geometry(self, mock_qgui: MagicMock) -> None:
        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        geom = WindowGeometry(x=50, y=50, width=350, height=600, visible=True)
        settings = AppSettings(ui=UISettings(window_geometry={STOS_BROWSER_KEY: geom}))
        browser = MagicMock(spec=QMainWindow)

        self.assertTrue(apply_saved_browser_geometry(settings, browser))
        browser.setGeometry.assert_called_once()
        browser.setVisible.assert_called_once_with(True)


class TestStartupBrowserPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    @patch("pyre.ui.windows.stoswindow.apply_saved_browser_geometry", return_value=False)
    @patch("pyre.ui.windows.stosfilebrowser.StosFileBrowserWindow.has_cached_folder", return_value=True)
    def test_docks_browser_when_stos_geometry_restored_but_browser_not_saved(
            self, _has_cached: MagicMock, _apply_browser: MagicMock) -> None:
        from pyre.ui.windows.stoswindow import StosWindow

        settings = AppSettings(ui=UISettings(stos_browser_folder="/tmp/stos"))
        anchor = MagicMock()
        browser = MagicMock(spec=QMainWindow)
        StosWindow._folder_browser = browser
        try:
            StosWindow.open_folder_browser_if_cached_folder_exists(
                settings, anchor, geometry_restored=True)
        finally:
            StosWindow._folder_browser = None
        anchor._layout_browser_left_of_composite.assert_called_once()

    @patch("pyre.ui.windows.stoswindow.StosWindow.apply_single_monitor_composite_layout")
    @patch("pyre.ui.windows.stoswindow.apply_saved_browser_geometry", return_value=False)
    @patch("pyre.ui.windows.stosfilebrowser.StosFileBrowserWindow.has_cached_folder", return_value=True)
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_single_monitor_layout_when_stos_not_restored(
            self,
            mock_qgui: MagicMock,
            _has_cached: MagicMock,
            _apply_browser: MagicMock,
            mock_layout: MagicMock) -> None:
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        settings = AppSettings(ui=UISettings(stos_browser_folder="/tmp/stos"))
        anchor = MagicMock()
        browser = MagicMock()
        browser.minimum_layout_width.return_value = 200
        StosWindow._folder_browser = browser
        try:
            StosWindow.open_folder_browser_if_cached_folder_exists(
                settings, anchor, geometry_restored=False)
        finally:
            StosWindow._folder_browser = None
        mock_layout.assert_called_once_with(anchor._window_manager)
        anchor._layout_browser_left_of_composite.assert_not_called()

    @staticmethod
    def _closed_browser_settings() -> AppSettings:
        closed = WindowGeometry(x=50, y=50, width=350, height=600, visible=False)
        return AppSettings(ui=UISettings(
            stos_browser_folder="/tmp/stos", window_geometry={STOS_BROWSER_KEY: closed}))

    @patch("pyre.ui.windows.stoswindow.StosWindow.apply_single_monitor_composite_layout")
    @patch("pyre.ui.windows.stosfilebrowser.StosFileBrowserWindow.has_cached_folder", return_value=True)
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_browser_closed_last_session_stays_closed(
            self,
            mock_qgui: MagicMock,
            _has_cached: MagicMock,
            mock_layout: MagicMock) -> None:
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        anchor = MagicMock()
        with patch.object(StosWindow, "_ensure_folder_browser") as ensure:
            StosWindow.open_folder_browser_if_cached_folder_exists(
                self._closed_browser_settings(), anchor, geometry_restored=False)
        ensure.assert_not_called()
        mock_layout.assert_called_once_with(anchor._window_manager)
        anchor._layout_browser_left_of_composite.assert_not_called()

    @patch("pyre.ui.windows.stoswindow.StosWindow.apply_single_monitor_composite_layout")
    @patch("pyre.ui.windows.stosfilebrowser.StosFileBrowserWindow.has_cached_folder", return_value=True)
    def test_browser_closed_last_session_keeps_restored_layout(
            self,
            _has_cached: MagicMock,
            mock_layout: MagicMock) -> None:
        from pyre.ui.windows.stoswindow import StosWindow

        anchor = MagicMock()
        with patch.object(StosWindow, "_ensure_folder_browser") as ensure:
            StosWindow.open_folder_browser_if_cached_folder_exists(
                self._closed_browser_settings(), anchor, geometry_restored=True)
        ensure.assert_not_called()
        mock_layout.assert_not_called()


class TestBrowserVisibleLastSession(unittest.TestCase):
    def test_no_saved_entry_counts_as_visible(self) -> None:
        self.assertTrue(browser_visible_last_session(AppSettings(ui=UISettings())))

    def test_saved_visibility_is_used(self) -> None:
        for visible in (True, False):
            geom = WindowGeometry(x=0, y=0, width=350, height=600, visible=visible)
            settings = AppSettings(ui=UISettings(window_geometry={STOS_BROWSER_KEY: geom}))
            self.assertEqual(browser_visible_last_session(settings), visible)


class TestBrowserMinimumLayoutWidth(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def test_minimum_width_fits_long_manual_label(self) -> None:
        from pyre.stos_manual_paths import BrowseMode, StosBrowserRow
        from pyre.ui.windows.stosfilebrowser import StosFileBrowserWindow

        browser = StosFileBrowserWindow(parent=None, settings=AppSettings())
        browser._rows = [
            StosBrowserRow(
                basename="73-74_ctrl-TEM_Blob_map-TEM_Blob.stos",
                auto_path="/a.stos",
                manual_path="/m.stos",
            ),
        ]
        browser._browse_mode = BrowseMode.stos_group
        width = browser.minimum_layout_width()
        self.assertGreaterEqual(width, 180)


class TestSingleMonitorCompositeLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def _window_manager(self):
        from pyre.interfaces.viewtype import ViewType

        source = MagicMock(spec=QMainWindow)
        target = MagicMock(spec=QMainWindow)
        composite = MagicMock(spec=QMainWindow)
        windows = {
            ViewType.Source: source,
            ViewType.Target: target,
            ViewType.Composite: composite,
        }
        window_manager = MagicMock()
        window_manager.__contains__ = lambda _self, key: key in windows
        window_manager.__getitem__ = lambda _self, key: windows[key]
        return window_manager, source, target, composite

    @patch("pyre.ui.windows.stoswindow.StosWindow.sync_window_visibility_menus")
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_hides_source_target_and_fills_work_area(
            self, mock_qgui: MagicMock, _sync: MagicMock) -> None:
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        window_manager, source, target, composite = self._window_manager()

        old_browser = StosWindow._folder_browser
        StosWindow._folder_browser = None
        try:
            with patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as mock_apply:
                StosWindow.apply_single_monitor_composite_layout(window_manager)
        finally:
            StosWindow._folder_browser = old_browser

        source.hide.assert_called_once()
        target.hide.assert_called_once()
        composite.show.assert_called_once()
        mock_apply.assert_called_once()
        args = mock_apply.call_args[0]
        self.assertIs(args[0], composite)
        self.assertEqual(args[1], 0)
        self.assertEqual(args[2], 0)
        self.assertEqual(args[3], 1920)
        self.assertEqual(args[4], 1080)

    @patch("pyre.ui.windows.stoswindow.StosWindow.sync_window_visibility_menus")
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_reserves_browser_strip_when_browser_visible(
            self, mock_qgui: MagicMock, _sync: MagicMock) -> None:
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        window_manager, source, target, composite = self._window_manager()

        browser = MagicMock()
        browser.isVisible.return_value = True
        browser.isMinimized.return_value = False
        browser.width.return_value = 350
        browser.minimum_layout_width.return_value = 200

        old_browser = StosWindow._folder_browser
        StosWindow._folder_browser = browser
        try:
            with patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as mock_apply:
                StosWindow.apply_single_monitor_composite_layout(window_manager)
        finally:
            StosWindow._folder_browser = old_browser

        source.hide.assert_called_once()
        target.hide.assert_called_once()
        composite.show.assert_called_once()
        self.assertEqual(mock_apply.call_count, 2)
        browser_args = mock_apply.call_args_list[0][0]
        composite_args = mock_apply.call_args_list[1][0]
        self.assertIs(browser_args[0], browser)
        self.assertEqual(browser_args[1:], (0, 0, 350, 1080))
        self.assertIs(composite_args[0], composite)
        self.assertEqual(composite_args[1:], (350, 0, 1570, 1080))


class TestRestoreOrientationLeavesBrowserAlone(unittest.TestCase):
    """View > Restore Orientation never opens the browser and gives its strip away when it is not open."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def _composite_frame(self, browser: MagicMock | None, handler: str) -> tuple[int, ...]:
        """Run the menu *handler* and return the frame it gives the composite window."""
        from pyre.interfaces.viewtype import ViewType
        from pyre.ui.windows.stoswindow import StosWindow

        windows = {view: MagicMock(spec=QMainWindow)
                   for view in (ViewType.Source, ViewType.Target, ViewType.Composite)}
        window = MagicMock()
        window._window_manager.__contains__ = lambda _self, key: key in windows
        window._window_manager.__getitem__ = lambda _self, key: windows[key]
        with patch.object(StosWindow, "_folder_browser", browser), \
                patch.object(StosWindow, "_ensure_folder_browser") as ensure, \
                patch.object(StosWindow, "sync_window_visibility_menus"), \
                patch.object(StosWindow, "_work_area_for_display", return_value=(0, 0, 1920, 1080)), \
                patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as apply:
            getattr(StosWindow, handler)(window)
        ensure.assert_not_called()
        if browser is not None:
            browser.show.assert_not_called()
        return {call.args[0]: call.args[1:] for call in apply.call_args_list}[windows[ViewType.Composite]]

    def test_browser_not_open_gets_no_room(self) -> None:
        hidden = MagicMock()
        hidden.isVisible.return_value = False
        minimized = MagicMock()
        minimized.isVisible.return_value = True
        minimized.isMinimized.return_value = True
        for name, browser in (("never opened", None), ("closed", hidden), ("minimized", minimized)):
            with self.subTest(browser=name):
                self.assertEqual(
                    self._composite_frame(browser, "onRestoreOrientationCompositeOnly"), (0, 0, 1920, 1080))
                self.assertEqual(
                    self._composite_frame(browser, "onRestoreOrientationAllWindows"), (0, 540, 1920, 540))

    def test_open_browser_keeps_its_strip(self) -> None:
        browser = MagicMock()
        browser.isVisible.return_value = True
        browser.isMinimized.return_value = False
        browser.width.return_value = 350
        browser.minimum_layout_width.return_value = 200
        self.assertEqual(
            self._composite_frame(browser, "onRestoreOrientationCompositeOnly"), (350, 0, 1570, 1080))
        self.assertEqual(
            self._composite_frame(browser, "onRestoreOrientationAllWindows"), (350, 540, 1570, 540))


class TestSingleMonitorAllWindowsLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv)

    @patch("pyre.ui.windows.stoswindow.StosWindow.sync_window_visibility_menus")
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_tiles_source_target_composite_beside_browser(
            self, mock_qgui: MagicMock, _sync: MagicMock) -> None:
        from pyre.interfaces.viewtype import ViewType
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]

        source = MagicMock(spec=QMainWindow)
        target = MagicMock(spec=QMainWindow)
        composite = MagicMock(spec=QMainWindow)
        windows = {
            ViewType.Source: source,
            ViewType.Target: target,
            ViewType.Composite: composite,
        }
        window_manager = MagicMock()
        window_manager.__contains__ = lambda _self, key: key in windows
        window_manager.__getitem__ = lambda _self, key: windows[key]

        browser = MagicMock()
        browser.isVisible.return_value = True
        browser.isMinimized.return_value = False
        browser.width.return_value = 320
        browser.minimum_layout_width.return_value = 200

        old_browser = StosWindow._folder_browser
        StosWindow._folder_browser = browser
        try:
            with patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as mock_apply:
                StosWindow.apply_single_monitor_all_windows_layout(window_manager)
        finally:
            StosWindow._folder_browser = old_browser

        source.show.assert_called_once()
        target.show.assert_called_once()
        composite.show.assert_called_once()
        self.assertEqual(mock_apply.call_count, 4)
        by_widget = {call.args[0]: call.args[1:] for call in mock_apply.call_args_list}
        self.assertEqual(by_widget[browser], (0, 0, 320, 1080))
        self.assertEqual(by_widget[source], (320, 0, 800, 540))
        self.assertEqual(by_widget[target], (1120, 0, 800, 540))
        self.assertEqual(by_widget[composite], (320, 540, 1600, 540))

    @patch("pyre.ui.windows.stoswindow.StosWindow.sync_window_visibility_menus")
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_uses_full_display_when_browser_hidden(
            self, mock_qgui: MagicMock, _sync: MagicMock) -> None:
        from pyre.interfaces.viewtype import ViewType
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]

        source = MagicMock(spec=QMainWindow)
        target = MagicMock(spec=QMainWindow)
        composite = MagicMock(spec=QMainWindow)
        windows = {
            ViewType.Source: source,
            ViewType.Target: target,
            ViewType.Composite: composite,
        }
        window_manager = MagicMock()
        window_manager.__contains__ = lambda _self, key: key in windows
        window_manager.__getitem__ = lambda _self, key: windows[key]

        browser = MagicMock()
        browser.isVisible.return_value = False

        old_browser = StosWindow._folder_browser
        StosWindow._folder_browser = browser
        try:
            with patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as mock_apply:
                StosWindow.apply_single_monitor_all_windows_layout(window_manager)
        finally:
            StosWindow._folder_browser = old_browser

        self.assertEqual(mock_apply.call_count, 3)
        by_widget = {call.args[0]: call.args[1:] for call in mock_apply.call_args_list}
        self.assertNotIn(browser, by_widget)
        self.assertEqual(by_widget[source], (0, 0, 960, 540))
        self.assertEqual(by_widget[target], (960, 0, 960, 540))
        self.assertEqual(by_widget[composite], (0, 540, 1920, 540))

    @patch("pyre.ui.windows.stoswindow.StosWindow.sync_window_visibility_menus")
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_one_display_layout_docks_browser_on_selected_screen(
            self, mock_qgui: MagicMock, _sync: MagicMock) -> None:
        from pyre.interfaces.viewtype import ViewType
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [
            _screen(QRect(0, 0, 1920, 1080)),
            _screen(QRect(1920, 0, 1920, 1080)),
        ]

        source = MagicMock(spec=QMainWindow)
        target = MagicMock(spec=QMainWindow)
        composite = MagicMock(spec=QMainWindow)
        windows = {
            ViewType.Source: source,
            ViewType.Target: target,
            ViewType.Composite: composite,
        }
        window_manager = MagicMock()
        window_manager.__contains__ = lambda _self, key: key in windows
        window_manager.__getitem__ = lambda _self, key: windows[key]

        browser = MagicMock()
        browser.isVisible.return_value = True
        browser.isMinimized.return_value = False
        browser.width.return_value = 320
        browser.minimum_layout_width.return_value = 200

        old_browser = StosWindow._folder_browser
        StosWindow._folder_browser = browser
        try:
            with patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as mock_apply:
                StosWindow.apply_single_monitor_all_windows_layout(window_manager, 1)
        finally:
            StosWindow._folder_browser = old_browser

        by_widget = {call.args[0]: call.args[1:] for call in mock_apply.call_args_list}
        self.assertEqual(by_widget[browser], (1920, 0, 320, 1080))
        self.assertEqual(by_widget[source], (2240, 0, 800, 540))
        self.assertEqual(by_widget[target], (3040, 0, 800, 540))
        self.assertEqual(by_widget[composite], (2240, 540, 1600, 540))

    @patch("pyre.ui.windows.stoswindow.StosWindow.sync_window_visibility_menus")
    @patch("PyQt6.QtGui.QGuiApplication")
    def test_layout_without_browser_minimizes_it_and_uses_whole_screen(
            self, mock_qgui: MagicMock, _sync: MagicMock) -> None:
        from pyre.interfaces.viewtype import ViewType
        from pyre.ui.windows.stoswindow import StosWindow

        mock_qgui.screens.return_value = [_screen(QRect(0, 0, 1920, 1080))]
        source = MagicMock(spec=QMainWindow)
        target = MagicMock(spec=QMainWindow)
        composite = MagicMock(spec=QMainWindow)
        windows = {ViewType.Source: source, ViewType.Target: target, ViewType.Composite: composite}
        window_manager = MagicMock()
        window_manager.__contains__ = lambda _self, key: key in windows
        window_manager.__getitem__ = lambda _self, key: windows[key]
        browser = MagicMock()
        browser.isVisible.return_value = True
        browser.isMinimized.return_value = False

        old_browser = StosWindow._folder_browser
        StosWindow._folder_browser = browser
        try:
            with patch("pyre.ui.windows.stoswindow.apply_frame_geometry_to_widget") as mock_apply:
                StosWindow.apply_single_monitor_all_windows_layout(window_manager, with_browser=False)
                all_windows = {call.args[0]: call.args[1:] for call in mock_apply.call_args_list}
                mock_apply.reset_mock()
                StosWindow.apply_single_monitor_composite_layout(window_manager, with_browser=False)
                composite_only = {call.args[0]: call.args[1:] for call in mock_apply.call_args_list}
        finally:
            StosWindow._folder_browser = old_browser

        browser.showMinimized.assert_called()
        self.assertNotIn(browser, all_windows)
        self.assertEqual(all_windows[source], (0, 0, 960, 540))
        self.assertEqual(all_windows[target], (960, 0, 960, 540))
        self.assertEqual(all_windows[composite], (0, 540, 1920, 540))
        self.assertEqual(composite_only, {composite: (0, 0, 1920, 1080)})


if __name__ == "__main__":
    unittest.main()
