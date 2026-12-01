"""Tests for pyre.open_request: .stos command-line paths and pyre:// links."""

from __future__ import annotations

import os
import unittest
from urllib.parse import quote

from pyre.open_request import (
    OpenRequestError,
    check_url_argv,
    parse_pyre_url,
    resolve_startup_stos,
    stos_path_from_url,
    validate_stos_path_syntax,
)


def _link(path: str) -> str:
    """Build a link the way the review site should: the whole path as one encoded value."""
    return "pyre://open?stos=" + quote(path, safe="")


def _exists(*paths: str):
    """An is_file stand-in that knows only *paths*."""
    known = set(paths)
    return lambda p: p in known


class TestValidateStosPathSyntax(unittest.TestCase):
    def test_accepts_drive_paths(self) -> None:
        self.assertEqual(validate_stos_path_syntax(r"C:\Volumes\RC3\a.stos"), r"C:\Volumes\RC3\a.stos")
        self.assertEqual(validate_stos_path_syntax(r"y:\x\B.STOS"), r"y:\x\B.STOS")

    def test_normalizes_forward_slashes_and_dots(self) -> None:
        self.assertEqual(validate_stos_path_syntax("Y:/Volumes/x/../a.stos"), r"Y:\Volumes\a.stos")

    def test_accepts_unc_paths(self) -> None:
        self.assertEqual(validate_stos_path_syntax(r"\\192.168.0.199\Data\RC3\1025-1024.stos"),
                         r"\\192.168.0.199\Data\RC3\1025-1024.stos")

    def test_rejects(self) -> None:
        for bad in (
            "",
            "a.stos",                           # relative
            r"Volumes\a.stos",                  # relative
            r"\Volumes\a.stos",                 # rooted, no drive
            "C:a.stos",                         # drive-relative
            r"\\server\a.stos",                 # UNC without share
            r"\\?\C:\a.stos",                   # device path
            r"\\.\C:\a.stos",                   # device path
            r"C:\a.txt",                        # wrong extension
            r"C:\a.stos.exe",
            r"C:\a.txt:evil.stos",              # alternate data stream
            "C:\\a\nb.stos",                    # control character
            'C:\\a" -stos C:\\b.stos',          # quote
            r"C:\a|calc.stos",
            "C:\\" + "a" * 2000 + ".stos",
        ):
            with self.subTest(path=bad), self.assertRaises(OpenRequestError):
                validate_stos_path_syntax(bad)


class TestParsePyreUrl(unittest.TestCase):
    def test_percent_decodes_drive_path(self) -> None:
        self.assertEqual(parse_pyre_url("pyre://open?stos=C%3A%5CVolumes%5CRC%203%5Ca%2Bb.stos"),
                         r"C:\Volumes\RC 3\a+b.stos")

    def test_plus_is_literal(self) -> None:
        self.assertEqual(parse_pyre_url(r"pyre://open?stos=C:\x\a+b.stos"), r"C:\x\a+b.stos")

    def test_round_trips_unc_and_unicode(self) -> None:
        for path in (r"\\192.168.0.199\Data\RC3\TEM\1025-1024.stos", r"D:\données\µm 70nm.stos"):
            with self.subTest(path=path):
                self.assertEqual(parse_pyre_url(_link(path)), path)

    def test_accepts_trailing_slash_and_case(self) -> None:
        self.assertEqual(parse_pyre_url("PYRE://Open/?stos=C%3A%5Ca.stos"), r"C:\a.stos")

    def test_rejects(self) -> None:
        for bad in (
            "",
            "http://open?stos=C%3A%5Ca.stos",
            "file:///C:/a.stos",
            "pyre://run?stos=C%3A%5Ca.stos",
            "pyre://open/x?stos=C%3A%5Ca.stos",
            "pyre://open",
            "pyre://open?",
            "pyre://open?stos=",
            "pyre://open?stos",
            "pyre://open?stos=C%3A%5Ca.stos&stos=C%3A%5Cb.stos",
            "pyre://open?stos=C%3A%5Ca.stos&cmd=calc",
            "pyre://open?STOS=C%3A%5Ca.stos",
            "pyre://open?stos=C%3A%5Ca.stos#x",
            "pyre://user@open?stos=C%3A%5Ca.stos",
            "pyre://open:80?stos=C%3A%5Ca.stos",
            'pyre://open?stos=C:\\a.stos" -stos C:\\b.stos',   # unencoded space and quote
            "pyre://open?stos=C%3A%5Ca.stos%22%20-stos%20C%3A%5Cb.stos",
            "pyre://open?stos=C%3A%5Ca.exe",
            "pyre://open?stos=C%3A%5Ca%00.stos",
            "pyre://open?stos=%FF.stos",                       # not UTF-8
            "pyre://open?stos=" + quote("https://example.com/a.stos", safe=""),
            "pyre://open?stos=" + quote("file:///C:/a.stos", safe=""),
            "pyre://open?stos=" + "A" * 5000,
        ):
            with self.subTest(url=bad), self.assertRaises(OpenRequestError):
                parse_pyre_url(bad)

    def test_web_address_message_explains(self) -> None:
        with self.assertRaisesRegex(OpenRequestError, "not from a web address"):
            parse_pyre_url(_link("https://example.com/a.stos"))

    def test_missing_file_rejected(self) -> None:
        with self.assertRaisesRegex(OpenRequestError, "does not exist"):
            stos_path_from_url(_link(r"C:\a.stos"), is_file=_exists())
        self.assertEqual(stos_path_from_url(_link(r"C:\a.stos"), is_file=_exists(r"C:\a.stos")), r"C:\a.stos")


class TestCheckUrlArgv(unittest.TestCase):
    def test_accepts_only_the_link(self) -> None:
        check_url_argv(["pyre.exe"])
        check_url_argv(["pyre.exe", r"C:\a.stos"])
        check_url_argv(["pyre.exe", "-stos", r"C:\a.stos"])
        check_url_argv(["pyre.exe", "--url", "pyre://open?stos=x"])
        check_url_argv(["pyre.exe", "--url=pyre://open?stos=x"])

    def test_rejects_extra_arguments(self) -> None:
        for argv in (
            ["pyre.exe", "--url", "pyre://open?stos=C:\\a.stos", "-stos", r"C:\b.stos"],
            ["pyre.exe", "--url", "pyre://open?stos=C:\\a.stos", "-Source", r"C:\x.png"],
            ["pyre.exe", "-stos", r"C:\b.stos", "--url", "pyre://open?stos=x"],
            ["pyre.exe", "--url"],
            ["pyre.exe", "--url=a", "b"],
        ):
            with self.subTest(argv=argv), self.assertRaises(OpenRequestError):
                check_url_argv(argv)


class TestResolveStartupStos(unittest.TestCase):
    def test_none_given(self) -> None:
        self.assertIsNone(resolve_startup_stos(None, None, None))

    def test_stos_option_unchanged(self) -> None:
        self.assertEqual(resolve_startup_stos("/new.stos", None, None, is_file=_exists()), "/new.stos")

    def test_positional_path(self) -> None:
        full = os.path.abspath("pair.STOS")
        self.assertEqual(resolve_startup_stos(None, "pair.STOS", None, is_file=_exists(full)), full)
        with self.assertRaisesRegex(OpenRequestError, "does not exist"):
            resolve_startup_stos(None, "pair.stos", None, is_file=_exists())
        with self.assertRaisesRegex(OpenRequestError, "Only .stos"):
            resolve_startup_stos(None, "image.png", None, is_file=lambda p: True)

    def test_url(self) -> None:
        self.assertEqual(
            resolve_startup_stos(None, None, _link(r"\\srv\share\a.stos"),
                                 is_file=_exists(r"\\srv\share\a.stos")),
            r"\\srv\share\a.stos")

    def test_more_than_one_rejected(self) -> None:
        with self.assertRaisesRegex(OpenRequestError, "not several"):
            resolve_startup_stos("a.stos", None, _link(r"C:\a.stos"), is_file=lambda p: True)
        with self.assertRaises(OpenRequestError):
            resolve_startup_stos(None, "a.stos", _link(r"C:\a.stos"), is_file=lambda p: True)


class TestParseStartupArguments(unittest.TestCase):
    """The launcher reports a rejected request instead of exiting, and never parses an injected option."""

    def setUp(self) -> None:
        try:
            from pyre import launcher
        except ImportError as e:  # PyQt6 or OpenGL missing on this runner
            self.skipTest(f"pyre.launcher not importable: {e}")
        self.parse = launcher.parse_startup_arguments

    def test_no_arguments(self) -> None:
        ns, err = self.parse(["pyre"])
        self.assertIsNone(err)
        self.assertIsNone(ns.stosFullPath)

    def test_stos_option_still_works(self) -> None:
        ns, err = self.parse(["pyre", "-stos", "/a.stos"])
        self.assertIsNone(err)
        self.assertEqual(ns.stosFullPath, "/a.stos")

    def test_injected_option_after_link_is_ignored(self) -> None:
        ns, err = self.parse(["pyre", "--url", _link(r"C:\a.stos"), "-stos", r"C:\b.stos"])
        self.assertIsInstance(err, OpenRequestError)
        self.assertIsNone(ns.stosFullPath)

    def test_missing_file_is_reported_not_opened(self) -> None:
        ns, err = self.parse(["pyre", "--url", _link(r"C:\no\such\pair.stos")])
        self.assertIsInstance(err, OpenRequestError)
        self.assertIsNone(ns.stosFullPath)


@unittest.skipUnless(os.name == "nt", "pyre:// paths are Windows drive or UNC paths")
class TestRealFile(unittest.TestCase):
    def test_existing_file_opens(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "Pair 1.stos")
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            self.assertEqual(os.path.normcase(stos_path_from_url(_link(path))), os.path.normcase(path))
            with self.assertRaises(OpenRequestError):
                stos_path_from_url(_link(os.path.join(folder, "missing.stos")))


if __name__ == "__main__":
    unittest.main()
