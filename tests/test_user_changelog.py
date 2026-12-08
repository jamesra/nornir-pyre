"""User changelog parsing and What's New version filtering."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from pyre.settings.app import AppSettings
from pyre.user_changelog import (
    markdown_for_versions,
    parse_changelog_sections,
    version_greater,
    versions_newer_than,
    whats_new_markdown,
)


_SAMPLE = """# Pyre user changelog

## 1.8.3 — not yet released

- **Fine-tune Spacebar.** Holding Space aligns each point once.

## 1.8.2 — 2026-11-01

- **Fix: Save Warped Image.** Saved the wrong image before.

## 1.7.7 — 2026-09-24

- **Cancel on STOS open.** In-flight registrations stop when you open another file.
"""


class TestUserChangelogParse(unittest.TestCase):
    def test_parse_sections(self) -> None:
        sections = parse_changelog_sections(_SAMPLE)
        self.assertEqual(set(sections), {"1.8.3", "1.8.2", "1.7.7"})
        self.assertIn("Fine-tune Spacebar", sections["1.8.3"])

    def test_parse_entries_keep_release_labels(self) -> None:
        from pyre.user_changelog import parse_changelog_entries

        entries = parse_changelog_entries(_SAMPLE)
        by_version = {version: label for version, label, _body in entries}
        self.assertEqual(by_version["1.8.3"], "not yet released")
        self.assertEqual(by_version["1.8.2"], "2026-11-01")
        self.assertEqual(by_version["1.7.7"], "2026-09-24")

    def test_version_greater(self) -> None:
        self.assertTrue(version_greater("1.8.3", "1.8.2"))
        self.assertFalse(version_greater("1.8.2", "1.8.3"))
        self.assertFalse(version_greater("1.8.2", "1.8.2"))

    def test_first_run_shows_only_current(self) -> None:
        sections = parse_changelog_sections(_SAMPLE)
        self.assertEqual(
            versions_newer_than(sections, last_shown=None, current="1.8.3"),
            ["1.8.3"],
        )

    def test_upgrade_shows_intervening_versions(self) -> None:
        sections = parse_changelog_sections(_SAMPLE)
        self.assertEqual(
            versions_newer_than(sections, last_shown="1.7.7", current="1.8.3"),
            ["1.8.3", "1.8.2"],
        )

    def test_already_shown_current_is_empty(self) -> None:
        sections = parse_changelog_sections(_SAMPLE)
        self.assertEqual(
            versions_newer_than(sections, last_shown="1.8.3", current="1.8.3"),
            [],
        )

    def test_markdown_for_versions(self) -> None:
        sections = parse_changelog_sections(_SAMPLE)
        md = markdown_for_versions(
            sections,
            ["1.8.3", "1.8.2"],
            release_labels={"1.8.3": "not yet released", "1.8.2": "2026-11-01"},
        )
        self.assertIn("## Pyre 1.8.3 — not yet released", md)
        self.assertIn("## Pyre 1.8.2 — 2026-11-01", md)
        self.assertNotIn("1.7.7", md)


class TestWhatsNewStartup(unittest.TestCase):
    def test_startup_skips_when_already_seen(self) -> None:
        from pyre.ui.whats_new import maybe_show_whats_new_after_upgrade

        settings = AppSettings(last_shown_changelog_version="1.8.3")
        with patch("pyre.ui.whats_new.package_version", return_value="1.8.3"), \
                patch("pyre.ui.whats_new.WhatsNewDialog") as dialog_cls, \
                patch("pyre.ui.whats_new.read_changelog_text", return_value=_SAMPLE):
            shown = maybe_show_whats_new_after_upgrade(None, settings)
        self.assertFalse(shown)
        dialog_cls.assert_not_called()

    def test_startup_shows_and_remembers(self) -> None:
        from pyre.ui.whats_new import maybe_show_whats_new_after_upgrade

        settings = AppSettings(last_shown_changelog_version="1.8.2")
        with patch("pyre.ui.whats_new.package_version", return_value="1.8.3"), \
                patch("pyre.ui.whats_new.WhatsNewDialog") as dialog_cls, \
                patch("pyre.ui.whats_new.save_app_settings") as save, \
                patch("pyre.ui.whats_new.read_changelog_text", return_value=_SAMPLE):
            dialog_cls.return_value.exec = MagicMock()
            shown = maybe_show_whats_new_after_upgrade(None, settings)
        self.assertTrue(shown)
        dialog_cls.assert_called_once()
        # Non-modal (Docs walk 2026-12-08: the modal dialog blocked Pyre until closed).
        dialog_cls.return_value.exec.assert_not_called()
        dialog_cls.return_value.setModal.assert_called_once_with(False)
        dialog_cls.return_value.show.assert_called_once()
        self.assertEqual(settings.last_shown_changelog_version, "1.8.3")
        save.assert_called_once()

    def test_startup_dialog_is_shown_without_blocking(self) -> None:
        import sys

        from PyQt6.QtWidgets import QApplication

        from pyre.ui import whats_new

        app = QApplication.instance() or QApplication(sys.argv)
        settings = AppSettings(last_shown_changelog_version="1.8.2")
        with patch("pyre.ui.whats_new.package_version", return_value="1.8.3"), \
                patch("pyre.ui.whats_new.save_app_settings"), \
                patch("pyre.ui.whats_new.read_changelog_text", return_value=_SAMPLE):
            # Returns while the dialog is still open: exec() would not return until it closed.
            shown = whats_new.maybe_show_whats_new_after_upgrade(None, settings)
        self.assertTrue(shown)
        self.assertEqual(len(whats_new._open_dialogs), 1)
        dialog = next(iter(whats_new._open_dialogs))
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isModal())
        dialog.close()
        app.processEvents()
        self.assertEqual(len(whats_new._open_dialogs), 0)


if __name__ == "__main__":
    unittest.main()
