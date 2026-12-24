"""release/announce_pyre_release.py: brief top post, one reply with the changelog in Slack mrkdwn, for the bot to post."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

_RELEASE = Path(__file__).resolve().parents[2] / "release"

_NOTES = """# Pyre 1.8.20 (Windows installer)

- **Fix: one.** See [the guide](https://example.org/guide).
<!-- 2026-12-23, internal detail. -->

---

- Versioned installer: `Pyre-1.8.20-Setup.exe`
"""


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("announce_pyre_release", _RELEASE / "announce_pyre_release.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAnnouncePyreRelease(unittest.TestCase):
    announce: ModuleType

    @classmethod
    def setUpClass(cls) -> None:
        cls.announce = _load()

    def test_top_post_is_brief(self) -> None:
        version = self.announce.version_from_tag("pyre-1.8.20")
        text = self.announce.top_post_text(version, self.announce.release_url("pyre-1.8.20"))
        self.assertEqual(f"New Pyre release: version 1.8.20. {self.announce.REPO_URL}/releases/tag/pyre-1.8.20",
                         text)

    def test_other_tags_are_refused(self) -> None:
        with self.assertRaises(SystemExit):
            self.announce.version_from_tag("v1.7.74")

    def test_reply_is_slack_text_without_maintainer_notes(self) -> None:
        reply = self.announce.markdown_to_slack(_NOTES)
        self.assertNotIn("internal detail", reply)
        self.assertNotIn("**", reply)
        self.assertIn("• *Fix: one.* See <https://example.org/guide|the guide>.", reply)
        self.assertIn("*Pyre 1.8.20 (Windows installer)*", reply)
        self.assertIn("• Versioned installer: `Pyre-1.8.20-Setup.exe`", reply)

    def test_prints_the_top_post_then_the_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes.md"
            notes.write_text(_NOTES, encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out), patch.object(sys.stdout, "reconfigure", create=True):
                self.announce.main(["--tag", "pyre-1.8.20", "--notes-file", str(notes)])
        top, reply = out.getvalue().strip().split(self.announce.REPLY_SEPARATOR)
        self.assertEqual(self.announce.top_post_text("1.8.20", self.announce.release_url("pyre-1.8.20")), top)
        self.assertEqual(self.announce.markdown_to_slack(_NOTES), reply)

if __name__ == "__main__":
    unittest.main()
