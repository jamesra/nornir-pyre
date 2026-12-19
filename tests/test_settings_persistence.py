"""Tests for :func:`pyre.settings.persistence.save_app_settings`."""

from __future__ import annotations

import builtins
import codecs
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

    def test_every_open_names_utf8(self):
        """Each file save_app_settings opens is opened as UTF-8, whatever the host locale or PYTHONUTF8."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.json")
            for replace_error in (None, PermissionError(5, "Access is denied")):
                with self.subTest(replace_error=replace_error), \
                        mock.patch.object(persistence, "settings_output_path", return_value=path), \
                        mock.patch.object(persistence.os, "replace", side_effect=replace_error,
                                          wraps=None if replace_error else os.replace), \
                        mock.patch.object(persistence, "open", create=True, wraps=builtins.open) as spy:
                    persistence.save_app_settings(AppSettings())
                self.assertTrue(spy.call_args_list)
                for call in spy.call_args_list:
                    encoding = call.kwargs.get("encoding")
                    self.assertIsNotNone(encoding, call)
                    self.assertEqual("utf-8", codecs.lookup(encoding).name, call)

    def test_replace_refused_writes_in_place(self):
        """When Windows refuses the replace (settings.json open elsewhere), the new settings are written in place."""
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "settings.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"previous": true}')
            changed = AppSettings(stos=StosSettings(stos_dirname="D:\\顕微鏡"))
            with mock.patch.object(persistence, "settings_output_path", return_value=path), \
                    mock.patch.object(persistence.os, "replace", side_effect=PermissionError(5, "Access is denied")):
                self.assertEqual(path, persistence.save_app_settings(changed))
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(changed, AppSettings.model_validate_json(handle.read()))
            self.assertEqual(["settings.json"], os.listdir(folder))


if __name__ == "__main__":
    unittest.main()
