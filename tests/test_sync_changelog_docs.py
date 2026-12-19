"""release/sync_pyre_user_changelog.py: the Sphinx page carries user text only, not maintainer comments."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

_SCRIPT = Path(__file__).resolve().parents[2] / "release" / "sync_pyre_user_changelog.py"

_SAMPLE = """# Pyre user changelog

<!--
Notes for maintainers.
-->

## 1.8.3 — not yet released

- **Fix: one.** First.
<!-- 2026-12-19, internal detail of one. -->
- **Fix: two.** Second.
<!-- a note
spanning two lines -->

- **Fix: three.** Third.
"""


def _load_script() -> ModuleType:
    """Import the release script by path (it is not a package)."""
    spec = importlib.util.spec_from_file_location("sync_pyre_user_changelog", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(_SCRIPT.is_file(), "release script not present (submodule checked out alone)")
class TestChangelogToRst(unittest.TestCase):
    def _rst(self) -> str:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "CHANGELOG.user.md"
            path.write_text(_SAMPLE, encoding="utf-8")
            return _load_script().changelog_to_rst(path)

    def test_comments_are_dropped(self) -> None:
        rst = self._rst()
        self.assertNotIn("<!--", rst)
        self.assertNotIn("internal detail", rst)
        self.assertNotIn("spanning two lines", rst)

    def test_bullets_stay_adjacent(self) -> None:
        lines = self._rst().splitlines()
        first = lines.index("* **Fix: one.** First.")
        self.assertEqual(lines[first + 1], "* **Fix: two.** Second.")
        self.assertEqual(lines[first + 2], "")
        self.assertEqual(lines[first + 3], "* **Fix: three.** Third.")


if __name__ == "__main__":
    unittest.main()
