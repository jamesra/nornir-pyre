#!/usr/bin/python
"""
Launcher module for the Pyre application.

This module serves as the main entry point for the Pyre application. It handles:
1. Command-line argument processing
2. Dependency injection container setup
3. Application initialization
4. Window creation and management
5. OpenGL context configuration

The module provides two main entry points:
- Run(): Legacy entry point for the application
- main_qt(): Modern entry point using the QT interface

Usage:
    To start Pyre with no arguments (empty workspace is valid)::

        pyre
        python -m pyre

    Optional command-line arguments:

    -Source: Path to the source (mapped) image
    -Target: Path to the target (control) image
    -Fixed / -Warped: Deprecated aliases for -Target / -Source
    -stos: Path to a STOS file to load
    -mosaic: Path to a mosaic file to load
    -tiles: Path to the tiles referred to in the mosaic file
    <path>: A .stos file to open (what Explorer passes on double-click)
    --url: A pyre://open?stos=<percent-encoded path> link (what a web browser passes);
        see pyre.open_request for the accepted form
"""

from __future__ import annotations
import sys
import atexit
import io

from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QSurfaceFormat

import argparse
import logging
import os

from dependency_injector.wiring import inject, Provide
from dependency_injector.providers import Provider

import matplotlib
import nornir_imageregistration

# Use Qt backend for matplotlib (compatible with PyQt6)
matplotlib.use('QtAgg')

import nornir_shared.misc
from pyre.interfaces.managers import IImageViewModelManager, IWindowManager
from pyre.interfaces.managers.image_manager import IImageManager
import pyre.ui
import pyre.gl_engine.shaders as shaders 
import pyre.resources
from pyre.interfaces.viewtype import ViewType
from . import resource_paths

from pyre.common import reset_stos_window_cameras
from pyre.container import IContainer
from pyre.stos_container import StosContainer
import pyre.commands.stos
from pyre.frozen_paths import configure_frozen_environment
from pyre.open_request import (OpenRequestError, check_url_argv, is_review_url, parse_review_url,
                               resolve_startup_stos)
from pyre.settings import AppSettings
from pyre.settings.persistence import save_app_settings
from pyre.ui.window_geometry import apply_saved_window_geometry, capture_window_geometry

from pyre.ui.windows.mosaicwindow import MosaicWindow
from pyre.ui.windows.stoswindow import StosWindow, _STOS_WINDOW_BASE_TITLES


class TeeOutput:
    """A class that writes to both console and a file"""

    def __init__(self, file_path: str, original_stream):
        self.file = open(file_path, 'w', encoding='utf-8', buffering=1)  # Line buffered
        self.original_stream = original_stream

    def write(self, text: str):
        if self.original_stream is not None:
            self.original_stream.write(text)
        self.file.write(text)
        self.file.flush()  # Ensure it's written immediately

    def flush(self):
        if self.original_stream is not None:
            self.original_stream.flush()
        self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


class TeeStderr:
    """A class that writes stderr to both console and a file"""

    def __init__(self, file_path: str, original_stderr, shared_file=None):
        # Use shared file if provided (from stdout), otherwise open our own
        if shared_file:
            self.file = shared_file
            self.own_file = False
        else:
            self.file = open(file_path, 'a', encoding='utf-8', buffering=1)  # Append mode
            self.own_file = True
        self.original_stderr = original_stderr

    def write(self, text: str):
        if self.original_stderr is not None:
            self.original_stderr.write(text)
        self.file.write(text)
        self.file.flush()  # Ensure it's written immediately

    def flush(self):
        if self.original_stderr is not None:
            self.original_stderr.flush()
        self.file.flush()

    def close(self):
        # Only close if we own the file (not if it's shared with stdout)
        if self.own_file and self.file:
            self.file.close()


_console_log_file = None
_console_stderr_file = None
_original_stdout = None
_original_stderr = None
_original_excepthook = None


def _exception_handler(exc_type, exc_value, exc_traceback):
    """Custom exception handler that ensures exceptions are logged to file"""
    global _console_log_file, _original_excepthook

    # Write exception to log file if available
    if _console_log_file and _console_log_file.file:
        import traceback
        try:
            _console_log_file.file.write("\n" + "=" * 80 + "\n")
            _console_log_file.file.write("UNHANDLED EXCEPTION:\n")
            _console_log_file.file.write("=" * 80 + "\n")
            traceback.print_exception(exc_type, exc_value, exc_traceback, file=_console_log_file.file)
            _console_log_file.file.write("=" * 80 + "\n")
            _console_log_file.file.flush()  # Ensure it's written immediately
        except Exception:
            pass  # Don't fail if we can't write to the log

    # Call original exception handler
    if _original_excepthook:
        _original_excepthook(exc_type, exc_value, exc_traceback)
    else:
        # Fallback to default behavior
        sys.__excepthook__(exc_type, exc_value, exc_traceback)


def _setup_console_logging():
    """Setup console logging to duplicate all output to a log file"""
    global _console_log_file, _console_stderr_file, _original_stdout, _original_stderr, _original_excepthook

    # Save original streams and exception handler
    _original_stdout = sys.stdout
    _original_stderr = sys.stderr
    _original_excepthook = sys.excepthook

    log_file_path = nornir_shared.misc.GetUnifiedConsoleLogPath()
    if log_file_path is None:
        # Fall back to the current working directory when no shared root is configured.
        log_file_path = os.path.join(os.getcwd(), 'pyre-console.log')
    else:
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

    # Create tee output that writes to both console and file
    # Share the same file handle between stdout and stderr
    _console_log_file = TeeOutput(log_file_path, _original_stdout)
    _console_stderr_file = TeeStderr(log_file_path, _original_stderr, shared_file=_console_log_file.file)
    sys.stdout = _console_log_file
    sys.stderr = _console_stderr_file

    # Install custom exception handler to capture unhandled exceptions
    sys.excepthook = _exception_handler

    # Register cleanup on exit
    def cleanup():
        global _console_log_file, _console_stderr_file, _original_stdout, _original_stderr, _original_excepthook
        # Flush before closing
        if _console_log_file:
            _console_log_file.flush()
        if _console_stderr_file:
            _console_stderr_file.flush()
        # Restore original streams
        if _console_log_file:
            _console_log_file.close()
            sys.stdout = _original_stdout
        if _console_stderr_file:
            _console_stderr_file.close()
            sys.stderr = _original_stderr
        # Restore original exception handler
        if _original_excepthook:
            sys.excepthook = _original_excepthook

    atexit.register(cleanup)

    # Write initial message using original stdout to avoid recursion
    if _original_stdout is not None:
        _original_stdout.write(f"Console output being logged to: {log_file_path}\n")
    _console_log_file.file.write(f"Console output being logged to: {log_file_path}\n")
    _console_log_file.file.flush()


def ProcessArgs():
    # conflict_handler = 'resolve' replaces old arguments with new if both use the same option flag
    parser = argparse.ArgumentParser('pyre', conflict_handler='resolve')

    parser.add_argument('-Source',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='Path to the source (mapped) image',
                        dest='SourceImageFullPath'
                        )

    parser.add_argument('-Target',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='Path to the target (control) image',
                        dest='TargetImageFullPath'
                        )

    parser.add_argument('-Fixed',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='(deprecated) use -Target',
                        dest='TargetImageFullPath'
                        )

    parser.add_argument('-Warped',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='(deprecated) use -Source',
                        dest='SourceImageFullPath'
                        )

    parser.add_argument('-stos',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='Path to the stos file to load',
                        dest='stosFullPath'
                        )

    parser.add_argument('-mosaic',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='Path to the mosaic file to load',
                        dest='mosaicFullPath'
                        )

    parser.add_argument('-tiles',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='Path to the tiles referred to in the mosaic file',
                        dest='mosaicTilesFullPath'
                        )

    parser.add_argument('stos_path',
                        nargs='?',
                        default=None,
                        help='A .stos file to open (Explorer passes this when you double-click one)',
                        )

    parser.add_argument('--url',
                        action='store',
                        required=False,
                        type=str,
                        default=None,
                        help='A pyre://open?stos=<percent-encoded path> or pyre://review?stos=<url>&submit=<url> '
                             'link to open (from a web browser)',
                        dest='pyre_url'
                        )

    return parser


def parse_startup_arguments(argv: list[str]) -> tuple[argparse.Namespace, OpenRequestError | None]:
    """Parse Pyre's command line and resolve the STOS to open from ``-stos``, a path or ``--url``.

    A rejected path or link does not stop Pyre: the error is returned for the caller to show,
    and ``stosFullPath`` is left ``None`` so the previous session is restored. A ``--url``
    command line with any other argument is rejected before argparse sees it.
    """
    parser = ProcessArgs()
    try:
        check_url_argv(argv)
    except OpenRequestError as e:
        return parser.parse_args([]), e
    arg_values = parser.parse_args(argv[1:])
    arg_values.review_request = None
    if is_review_url(arg_values.pyre_url):
        # Downloaded and opened in process_arguments, once the windows exist (pyre.review_session).
        try:
            arg_values.review_request = parse_review_url(arg_values.pyre_url)
        except OpenRequestError as e:
            return arg_values, e
        arg_values.pyre_url = None
        return arg_values, None
    try:
        arg_values.stosFullPath = resolve_startup_stos(
            arg_values.stosFullPath, arg_values.stos_path, arg_values.pyre_url)
    except OpenRequestError as e:
        arg_values.stosFullPath = None
        return arg_values, e
    return arg_values, None


def readme(path) -> str:
    """Load bundled help text; matches resource_paths (prefers repo README.rst)."""
    import pyre.resource_paths as resource_paths
    return resource_paths.readme_text_with_fallback(path)


def build_container() -> IContainer:
    module_dir = os.path.dirname(__file__)
    container_interface = IContainer()

    settings = container_interface.settings()  # type: AppSettings

    stos_container = StosContainer()
    readme_path = settings.readme
    stos_container.config.readme.from_value(readme(readme_path))
    stos_container.init_resources()
    container_interface.override(stos_container)
    container_interface.action_command_map.override(stos_container.action_command_map)

    # Ensure we intialize the shaders and textures before anyone can subscribe to context creation events
    glcontext_manager = stos_container.glcontext_manager()
    glcontext_manager.add_glcontext_added_event_listener(lambda context: shaders.InitializeShaders()) 
    glcontext_manager.add_glcontext_added_event_listener(
        lambda context: pyre.resources.point_textures.PointTextures.LoadTextures())

    # Set the default commands for stos files
    # container_interface.action_command_map = pyre.commands.action_command_map
    # container_interface.transform_control_point_action_maps.override(pyre.commands.transform_control_point_action_maps)
    # container_interface.transform_control_point_action_maps = pyre.commands.transform_control_point_action_maps
    # f = stos_container.transform_control_point_action_maps()
    # result = f[nornir_imageregistration.transforms.TransformType.GRID]

    # Note: ObservableSet no longer needs a call_wrapper with Qt's signal/slot mechanism

    container_interface.check_dependencies()
    container_interface.wire(modules=[__name__], packages=['pyre'])
    stos_container.check_dependencies()
    stos_container.wire(modules=[__name__], packages=['pyre'])

    stos_transform_controller = container_interface.transform_controller()
    transform_gl_buffer_manager = container_interface.transform_gl_buffer_manager()
    transform_gl_buffer_manager.add(stos_transform_controller)

    atexit.register(SaveSettings, settings_provider=container_interface.settings)

    return container_interface


# Registered explicitly in InitializeContainer with the live provider. A bare
# ``@atexit.register`` here fired a second time after the DI resource was torn down,
# re-loading settings from disk just to write them back.
def SaveSettings(settings_provider: Provider[AppSettings] = Provide[IContainer.settings].provider):
    settings = settings_provider()
    output_file = save_app_settings(settings)

    print(f"Saved settings to {output_file}")


def DefineDefaultSurface():
    """Define the default surface format for OpenGL"""
    format = QSurfaceFormat()
    format.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    format.setVersion(4, 1)
    format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    format.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    format.setDepthBufferSize(16)
    if nornir_imageregistration.in_debug_mode():
        format.setOption(QSurfaceFormat.FormatOption.DebugContext)  # Enable debug output

    QSurfaceFormat.setDefaultFormat(format)


@inject
def Run(image_manager: IImageManager = Provide[IContainer.image_manager],
        image_viewmodel_manager: IImageViewModelManager = Provide[IContainer.image_viewmodel_manager]):
    configure_frozen_environment()

    # Build the container first (before setting up logging to avoid pickling issues)
    container = build_container()

    # Setup console logging to duplicate all output to a log file
    # Done after container build to avoid dependency injection pickling issues
    _setup_console_logging()

    # Resolve services from the wired container (not @inject defaults — wiring happens in build_container).
    image_manager = container.image_manager()
    image_viewmodel_manager = container.image_viewmodel_manager()
    stos_transform_controller = container.transform_controller()

    print("Starting Pyre")

    nornir_shared.misc.SetupLogging(Level=logging.WARNING)
    # Keep per-point registration INFO lines (queued points, process-pool dispatch,
    # applied deltas; a few lines per point) so slow or repeated registrations can
    # be diagnosed. Only these two loggers are raised. With NORNIR_LOG_ROOT set they
    # land in the session log file (the console handler stays at WARNING); without
    # it, basicConfig's stream handler prints them, which the console tee captures.
    for registration_logger in ("pyre.commands.stos.registercontrolpointcommand",
                                "pyre.controllers.transformcontroller"):
        logging.getLogger(registration_logger).setLevel(logging.INFO)
    # NDJSON/.pstats under NORNIR_LOG_ROOT; cProfile only during registration jobs.
    from pyre.phase_profile import ensure_configured
    ensure_configured()

    pyre.state.set_current_stos_config(pyre.state.StosState(
        transform_controller=stos_transform_controller,
        image_manager=image_manager,
        image_viewmodel_manager=image_viewmodel_manager,
        image_loader=container.image_loader(),
        window_manager=container.window_manager(),
    ))
    pyre.state.set_current_mosaic_config(pyre.state.MosaicState())

    # Run the QT application
    main_qt(window_manager=container.window_manager(), stos_transform_controller=stos_transform_controller)


def main_qt(window_manager: IWindowManager = Provide[IContainer.window_manager],
            stos_transform_controller: pyre.state.TransformController = Provide[IContainer.transform_controller],
            settings: AppSettings = Provide[IContainer.settings]):
    """Main entry point for the QT version of the application"""
    # Context Sharing must be set before creating QApplication
    arg_values, open_request_error = parse_startup_arguments(sys.argv)

    DefineDefaultSurface()
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)

    # Create the QT application (or get existing instance)
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    else:
        print("Warning: QApplication instance already exists, reusing it")

    # Qt silently ignores AA_ShareOpenGLContexts once a QApplication exists, so reusing one
    # created elsewhere can leave sharing off. Every shader program is compiled once at
    # module level and used from all STOS panels, which is only valid while contexts share,
    # so report it here rather than letting panels render with names from another context.
    from pyre.gl_engine.helpers import context_sharing_enabled
    if not context_sharing_enabled():
        print("ERROR: OpenGL context sharing is not enabled (AA_ShareOpenGLContexts). "
              "Shader programs are compiled once and shared across STOS panels, so "
              "rendering in secondary windows will be incorrect. This happens when a "
              "QApplication was created before Pyre could set the attribute.")

    from pyre.qt_eventmanager import init_main_thread_dispatcher
    init_main_thread_dispatcher()

    from pyre.controllers.transformcontroller import start_alignment_process_pool_warmup
    start_alignment_process_pool_warmup()

    # Create the windows
    # mosaic_window = MosaicWindow(None, 1, "Mosaic Viewer")

    # Create STOS windows for source, target, and composite views
    source_window = StosWindow(None, ViewType.Source, "Source Image", ViewType.Source)
    target_window = StosWindow(None, ViewType.Target, "Target Image", ViewType.Target)
    composite_window = StosWindow(
        None, ViewType.Composite, _STOS_WINDOW_BASE_TITLES[ViewType.Composite], ViewType.Composite)

    window_manager.add(ViewType.Source, source_window)
    window_manager.add(ViewType.Target, target_window)
    window_manager.add(ViewType.Composite, composite_window)

    geometry_restored = apply_saved_window_geometry(settings, window_manager)
    if geometry_restored:
        StosWindow.sync_window_visibility_menus(window_manager)

    for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
        if view_type in window_manager:
            window_manager[view_type].show()
            window_manager[view_type].raise_()

    def _persist_window_geometry() -> None:
        capture_window_geometry(settings, window_manager)

    app.aboutToQuit.connect(_persist_window_geometry)

    def process_arguments():
        if open_request_error is not None:
            logging.getLogger(__name__).warning("STOS open request rejected: %s", open_request_error)
            QMessageBox.warning(
                None,
                "Could Not Open STOS File",
                f"{open_request_error}\n\nPyre will start with the previous session.",
            )
        review_request = getattr(arg_values, "review_request", None)
        if review_request is not None:
            from pyre.ui.review_mode import open_review
            arg_values.stosFullPath = open_review(review_request, window_manager[ViewType.Composite])
        pyre.state.UpdateSettingsFromArguments(arg_values)
        try:
            pyre.state.InitializeStateFromSettings(stos_transform_controller)
        except FileNotFoundError as e:
            QMessageBox.warning(
                None,
                "File Not Found",
                f"The saved STOS file could not be found (the drive may be unmounted):\n\n{e}"
                f"\n\nPyre will start with an empty workspace.",
            )
        except ValueError as e:
            QMessageBox.warning(
                None,
                "Could Not Load STOS File",
                f"The saved STOS file could not be parsed:\n\n{e}"
                f"\n\nPyre will start with an empty workspace.",
            )
        except KeyError as e:
            QMessageBox.warning(
                None,
                "Startup",
                f"Could not restore the previous session:\n\n{e}"
                f"\n\nPyre will start with an empty workspace.",
            )
        StosWindow.update_window_titles(settings, window_manager)
        if ViewType.Composite in window_manager:
            from pyre.ui.windows.stosfilebrowser import StosFileBrowserWindow
            StosWindow.open_folder_browser_if_cached_folder_exists(
                settings,
                window_manager[ViewType.Composite],
                geometry_restored=geometry_restored,
            )
            if not geometry_restored:
                from PyQt6.QtGui import QGuiApplication
                display_count = len(QGuiApplication.screens())
                if display_count == 1:
                    if not StosFileBrowserWindow.has_cached_folder(settings):
                        StosWindow.apply_single_monitor_composite_layout(window_manager)
                else:
                    for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
                        window_manager[view_type].setPosition()
                # The images were framed for the windows' initial size; frame them again once Qt has laid these out.
                QTimer.singleShot(0, lambda: reset_stos_window_cameras(window_manager))
        # Force repaint so control-point draw-time sync runs with loaded transform
        for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
            if view_type in window_manager:
                window_manager[view_type].update()

        # After windows and session restore: show What's New once per upgrade.
        parent = window_manager[ViewType.Composite] if ViewType.Composite in window_manager else None
        from pyre.ui.whats_new import maybe_show_whats_new_after_upgrade
        maybe_show_whats_new_after_upgrade(parent, settings)

    # Schedule the initialization to occur after the event loop starts
    QTimer.singleShot(0, process_arguments)

    # Run the application
    exit_code = app.exec()
    sys.exit(exit_code)


if __name__ == "__main__":
    Run()
