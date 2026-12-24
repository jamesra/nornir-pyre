"""release/announce_pyre_release.py: brief top post, one reply with the changelog in Slack mrkdwn."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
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

    def _run(self, history: list[dict]) -> list[tuple[str, dict]]:
        calls: list[tuple[str, dict]] = []

        def fake(method: str, token: str, payload: dict, form: bool = False) -> dict:
            calls.append((method, payload))
            if method == "conversations.history":
                return {"ok": True, "messages": history}
            return {"ok": True, "ts": "111.222"}

        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes.md"
            notes.write_text(_NOTES, encoding="utf-8")
            with patch.object(self.announce, "_slack", fake), patch.dict("os.environ", {"SLACK_BOT_TOKEN": "t"}):
                self.announce.main(["--tag", "pyre-1.8.20", "--notes-file", str(notes), "--channel", "C1"])
        return calls

    def test_posts_one_top_message_and_one_thread_reply(self) -> None:
        posts = [p for m, p in self._run([]) if m == "chat.postMessage"]
        self.assertEqual(2, len(posts))
        self.assertNotIn("thread_ts", posts[0])
        self.assertEqual("111.222", posts[1]["thread_ts"])

    def test_an_announced_release_is_not_posted_again(self) -> None:
        version = self.announce.version_from_tag("pyre-1.8.20")
        top = self.announce.top_post_text(version, self.announce.release_url("pyre-1.8.20"))
        calls = self._run([{"text": top, "bot_id": "B1"}])
        self.assertEqual([], [m for m, _ in calls if m == "chat.postMessage"])


if __name__ == "__main__":
    unittest.main()
