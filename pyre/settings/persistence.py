"""Where AppSettings live on disk and how they are written."""

from __future__ import annotations

import contextlib
import logging
import os

from pyre.frozen_paths import is_frozen, user_settings_path
from pyre.settings.app import AppSettings

logger = logging.getLogger(__name__)


def settings_output_path() -> str:
    """Path of the settings JSON: the user profile when frozen, else ``pyre/settings.json``."""
    if is_frozen():
        settings_path = user_settings_path()
        os.makedirs(os.path.dirname(settings_path), exist_ok=True)
        return settings_path
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'settings.json')


def save_app_settings(settings: AppSettings) -> str:
    """Write ``settings`` to disk and return the path.

    Called at exit and whenever a settings dialog is accepted, so a debugger stop or
    crash between edits and shutdown does not lose the change.

    Writes UTF-8 (the encoding ``pyre.container`` reads) to a temporary file next to
    the target, then replaces the target, so a failed or interrupted save keeps the
    previous settings instead of an empty or partial file. Windows refuses the replace
    while another process holds settings.json open; the same text is then written in
    place.
    """
    output_file = settings_output_path()
    temp_file = output_file + '.tmp'
    text = settings.model_dump_json(indent=4)
    try:
        with open(temp_file, 'w', encoding='utf-8') as file:
            file.write(text)
        try:
            os.replace(temp_file, output_file)
        except PermissionError:
            with open(output_file, 'w', encoding='utf-8') as file:
                file.write(text)
    finally:
        with contextlib.suppress(OSError):
            os.remove(temp_file)
    logger.info("Saved settings to %s", output_file)
    return output_file
