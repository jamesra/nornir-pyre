"""
Pytest hooks and helpers for nornir-pyre.

Headless / Dev Container runs set ``NORNIR_HEADLESS=1`` and omit PyQt6; Qt OpenGL
scratch scripts under ``tests/`` must not be imported during collection (see
``pytest_ignore_collect`` below). Parity with umbrella policy is described in
``docs/docker/cursor_dev.rst``.
"""

from __future__ import annotations

from pathlib import Path

from nornir_shared.headless import is_headless

__all__ = ["is_headless"]

_PYRE_ROOT = Path(__file__).resolve().parent
_TEST_DIR = _PYRE_ROOT / "tests"

# Module names that import PyQt at top level but are not pytest suites.
_IGNORED_TEST_MODULE_NAMES = frozenset(
    {
        "test_enum.py",
        "test_enum2.py",
        "test_qopengl.py",
    }
)


def _missing_app_dependencies() -> list[str]:
    """Pyre's runtime packages that are not installed (headless dev images ship neither)."""
    import importlib.util

    return [name for name in ("PyQt6", "dependency_injector") if importlib.util.find_spec(name) is None]


_MISSING_APP_DEPENDENCIES = _missing_app_dependencies()


def pytest_report_header(config) -> str | None:  # noqa: ARG001
    """Say once why pyre's tests were not collected, instead of one collection error per module."""
    if _MISSING_APP_DEPENDENCIES:
        return f"nornir-pyre tests not collected: {', '.join(_MISSING_APP_DEPENDENCIES)} not installed"
    return None


def pytest_ignore_collect(collection_path: Path, config) -> bool | None:  # noqa: ARG001
    """Do not collect Qt/OpenGL driver scripts as test modules (avoids PyQt import in headless).

    Without PyQt6 or dependency_injector no pyre test module imports (an umbrella headless run in dev-cursor-base
    had 101 collection errors, Docs RC 2026-12-08), so the whole tests folder is left out; CI installs both.
    """
    try:
        resolved = collection_path.resolve()
    except OSError:
        return None
    try:
        resolved.relative_to(_TEST_DIR)
    except ValueError:
        return None

    if _MISSING_APP_DEPENDENCIES:
        return True

    name = resolved.name
    if name in _IGNORED_TEST_MODULE_NAMES or name.endswith("_qt.py"):
        return True
    # ``test_pure_units`` imports ``pyre.gl_engine``, which pulls in PyQt6 (ShaderVAO). Headless
    # cursor-dev does not install PyQt6; skip collection when the binding is absent.
    if name == "test_pure_units.py":
        import importlib.util

        if importlib.util.find_spec("PyQt6") is None:
            return True
    return None


def pytest_runtest_setup(item) -> None:  # noqa: ARG001
    """Keep the Qt main-thread dispatcher on the GUI thread.

    Earlier tests may construct it from a pool worker via ``qt_post_to_main``.
    Posts then never run under ``processEvents`` on the test thread.
    """
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        return
    app = QApplication.instance()
    if app is None:
        return
    try:
        from pyre import qt_eventmanager as qem
    except Exception:
        return
    dispatcher = qem._main_thread_dispatcher
    if dispatcher is not None and dispatcher.thread() == app.thread():
        return
    qem._main_thread_dispatcher = None
    qem.init_main_thread_dispatcher()
