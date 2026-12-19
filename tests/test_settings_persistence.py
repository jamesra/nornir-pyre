"""Tests for :func:`pyre.settings.persistence.save_app_settings`."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from hypothesis import example, given, settings
from hypothesis import strategies as st

from pyre.settings import persistence
from pyre.settings.app import AppSettings, StosSettings

# Folder names as users type them: any printable text, including characters the
# Windows locale code page (cp1252) cannot encode. Path separators and NUL are
# left out because a folder name cannot hold them.
folder_names = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc"), blacklist_characters="/\\"),
    min_size=1,
    max_size=40,
)


class SaveAppSettingsTest(unittest.TestCase):
    """save_app_settings writes UTF-8 that the loader reads back, and never leaves a partial file."""

    @given(name=folder_names)
    @example(name="顕微鏡")  # CJK: not in cp1252, raised UnicodeEncodeError
    @example(name="μm sections")  # Greek mu (U+03BC): not in cp1252
    @example(name="Müller")  # in cp1252: written as a byte the UTF-8 loader rejected
    @settings(max_examples=50, deadline=None)
    def test_non_ascii_paths_round_trip(self, name: str):
        """Settings holding any folder name load back equal with the loader's UTF-8 decoding."""
        original = AppSettings(stos=StosSettings(stos_dirname=os.path.join("D:\\", name)))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.json")
            with mock.patch.object(persistence, "settings_output_path", return_value=path):
                self.assertEqual(path, persistence.save_app_settings(original))
            with open(path, encoding="utf-8") as handle:  # as pyre.container reads it
                loaded = AppSettings.model_validate_json(handle.read())
        self.assertEqual(original, loaded)

    def test_failed_save_keeps_previous_file(self):
        """A save that fails before the new file is in place leaves the previous settings and no temp file."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"previous": true}')
            changed = AppSettings(stos=StosSettings(stos_dirname="D:\\new"))
            with mock.patch.object(persistence, "settings_output_path", return_value=path), \
                    mock.patch.object(persistence.os, "replace", side_effect=OSError("disk full")), \
                    self.assertRaises(OSError):
                persistence.save_app_settings(changed)
            with open(path, encoding="utf-8") as handle:
                self.assertEqual('{"previous": true}', handle.read())
            self.assertEqual(["settings.json"], os.listdir(folder))


if __name__ == "__main__":
    unittest.main()
