"""Validate a STOS file named on Pyre's command line or in a ``pyre://`` link.

The Windows installer registers Pyre for ``.stos`` files (Explorer starts ``pyre.exe "<path>"``)
and for the ``pyre:`` URL scheme (the browser starts ``pyre.exe --url "<url>"``). A web page can
start the second, so a link is parsed strictly and only ever yields the path of an existing
``.stos`` file, which Pyre then opens the way **File > Open** does. Nothing here runs a shell.

Link format::

    pyre://open?stos=<percent-encoded absolute path>

The path is percent-encoded as one query value (JavaScript ``encodeURIComponent``, Python
``urllib.parse.quote(path, safe='')``). ``+`` is a literal plus, not a space. The path must be a
drive path (``C:\\...``) or a UNC path (``\\\\server\\share\\...``) to an existing file ending in
``.stos`` (any case).

Review links (the review site's "Open in Pyre"; see :mod:`pyre.review_session`)::

    pyre://review?stos=<percent-encoded http(s) URL>&submit=<percent-encoded http(s) URL>

Pyre downloads that .stos and the images and masks it names by URL, and File > Submit to Review posts the
registration to the submit URL.
"""

from __future__ import annotations

import ntpath
import os
import re
from collections.abc import Callable, Sequence
from urllib.parse import unquote, urlsplit

from pyre.review_session import ReviewRequest

URL_SCHEME = "pyre"
URL_ACTION = "open"
URL_REVIEW_ACTION = "review"
URL_STOS_KEY = "stos"
URL_ARGUMENT = "--url"
STOS_EXTENSION = ".stos"

# Longest link or path accepted; well past Windows' 32767-character path limit is never needed.
_MAX_URL_LENGTH = 4096
_MAX_PATH_LENGTH = 1024

_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
# \\server\share\rest: server and share are non-empty and contain no separators.
_UNC_PATH = re.compile(r"^[\\/]{2}[^\\/]+[\\/][^\\/]+[\\/].+")
# Characters that are never part of a Windows file name (':' is checked separately).
_FORBIDDEN_PATH_CHARS = frozenset('<>"|?*')


class OpenRequestError(ValueError):
    """A STOS argument or ``pyre://`` link was rejected; the message is shown to the user."""


def validate_stos_path_syntax(path: str) -> str:
    """Check that *path* is an absolute Windows drive or UNC path ending in ``.stos``.

    Returns:
        The path normalized with backslashes (``ntpath.normpath``).

    Raises:
        OpenRequestError: The path is relative, a device path (``\\\\?\\``, ``\\\\.\\``), names an
            alternate data stream, holds characters Windows does not allow, or is not a ``.stos``.
    """
    if not path:
        raise OpenRequestError("No STOS file path was given.")
    if len(path) > _MAX_PATH_LENGTH:
        raise OpenRequestError(f"The STOS file path is longer than {_MAX_PATH_LENGTH} characters.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise OpenRequestError("The STOS file path contains control characters.")
    if any(ch in _FORBIDDEN_PATH_CHARS for ch in path):
        raise OpenRequestError(f"The STOS file path contains a character Windows does not allow: {path}")

    is_drive = _DRIVE_PATH.match(path) is not None
    is_unc = _UNC_PATH.match(path) is not None
    if not (is_drive or is_unc):
        raise OpenRequestError(
            "The STOS file path must be a full drive path (C:\\...) or a network path "
            f"(\\\\server\\share\\...): {path}")
    if is_unc and path[2] in "?.":
        raise OpenRequestError(f"Device paths are not accepted: {path}")
    # A ':' after the drive letter names an alternate data stream (file.txt:x.stos).
    if ":" in (path[2:] if is_drive else path):
        raise OpenRequestError(f"The STOS file path contains ':' after the drive letter: {path}")

    normalized = ntpath.normpath(path)
    if not normalized.lower().endswith(STOS_EXTENSION):
        raise OpenRequestError(f"Only .stos files can be opened this way: {path}")
    return normalized


def validate_stos_file(path: str, is_file: Callable[[str], bool] = os.path.isfile) -> str:
    """Check the syntax of *path* and that it names an existing file.

    Raises:
        OpenRequestError: As :func:`validate_stos_path_syntax`, or the file does not exist.
    """
    normalized = validate_stos_path_syntax(path)
    if not is_file(normalized):
        raise OpenRequestError(f"The STOS file does not exist or cannot be reached:\n{normalized}")
    return normalized


def _split_pyre_url(url: str, action: str, keys: tuple[str, ...]) -> dict[str, str]:
    """Check a ``pyre://<action>?k=v&...`` link's shape and return each key's decoded value (each exactly once)."""
    if not url:
        raise OpenRequestError("The pyre link is empty.")
    if len(url) > _MAX_URL_LENGTH:
        raise OpenRequestError(f"The pyre link is longer than {_MAX_URL_LENGTH} characters.")
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise OpenRequestError("The pyre link contains spaces or control characters; "
                               "its values must be percent-encoded.")
    try:
        parts = urlsplit(url)
    except ValueError as e:
        raise OpenRequestError(f"The pyre link could not be parsed: {e}") from e
    form = "&".join(f"{k}=<...>" for k in keys)
    if parts.scheme.lower() != URL_SCHEME:
        raise OpenRequestError(f"Only {URL_SCHEME}:// links are accepted, not: {url}")
    if parts.netloc.lower() != action or parts.path not in ("", "/"):
        raise OpenRequestError(f"Unknown pyre link action. Expected {URL_SCHEME}://{action}?{form}: {url}")
    if parts.fragment:
        raise OpenRequestError(f"The pyre link must not have a #fragment: {url}")
    values: dict[str, list[str]] = {k: [] for k in keys}
    for pair in parts.query.split("&") if parts.query else []:
        key, sep, raw_value = pair.partition("=")
        if key not in values or not sep:
            raise OpenRequestError(f"The pyre link may only contain {form}, not '{pair}'.")
        try:
            values[key].append(unquote(raw_value, encoding="utf-8", errors="strict"))
        except UnicodeDecodeError as e:
            raise OpenRequestError(f"The pyre link is not valid UTF-8: {e}") from e
    out = {}
    for key, found in values.items():
        if len(found) != 1 or not found[0]:
            raise OpenRequestError(f"The pyre link must contain {key}=<...> exactly once: {url}")
        out[key] = found[0]
    return out


def is_review_url(url: str | None) -> bool:
    """True for a ``pyre://review`` link (checked in full by :func:`parse_review_url`)."""
    if not url:
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.lower() == URL_SCHEME and parts.netloc.lower() == URL_REVIEW_ACTION


def parse_review_url(url: str) -> ReviewRequest:
    """Return the .stos and submit URLs of a ``pyre://review?stos=<url>&submit=<url>`` link.

    Raises:
        OpenRequestError: The link's shape is wrong, or either value is not an http(s) URL with a host.
    """
    values = _split_pyre_url(url, URL_REVIEW_ACTION, ("stos", "submit"))
    for key, value in values.items():
        try:
            parts = urlsplit(value)
        except ValueError as e:
            raise OpenRequestError(f"The review link's {key} URL could not be parsed: {e}") from e
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            raise OpenRequestError(f"The review link's {key} must be an http(s) URL: {value}")
        if any(ord(ch) <= 32 or ord(ch) == 127 for ch in value):
            raise OpenRequestError(f"The review link's {key} URL contains spaces or control characters: {value}")
    return ReviewRequest(stos_url=values["stos"], submit_url=values["submit"])


def parse_pyre_url(url: str) -> str:
    """Return the STOS path from a ``pyre://open?stos=<path>`` link, syntax-checked only.

    The check that the file exists is :func:`validate_stos_file`'s; see
    :func:`stos_path_from_url`.

    Raises:
        OpenRequestError: Any other scheme, action, query key, a repeated or empty ``stos``
            value, a fragment, user/port parts, or an invalid path.
    """
    if not url:
        raise OpenRequestError("The pyre link is empty.")
    if len(url) > _MAX_URL_LENGTH:
        raise OpenRequestError(f"The pyre link is longer than {_MAX_URL_LENGTH} characters.")
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise OpenRequestError("The pyre link contains spaces or control characters; "
                               "the path must be percent-encoded.")

    try:
        parts = urlsplit(url)
    except ValueError as e:
        raise OpenRequestError(f"The pyre link could not be parsed: {e}") from e

    if parts.scheme.lower() != URL_SCHEME:
        raise OpenRequestError(f"Only {URL_SCHEME}:// links are accepted, not: {url}")
    if parts.netloc.lower() != URL_ACTION or parts.path not in ("", "/"):
        raise OpenRequestError(
            f"Unknown pyre link action. The only form is "
            f"{URL_SCHEME}://{URL_ACTION}?{URL_STOS_KEY}=<path>: {url}")
    if parts.fragment:
        raise OpenRequestError(f"The pyre link must not have a #fragment: {url}")

    values: list[str] = []
    for pair in parts.query.split("&") if parts.query else []:
        key, sep, raw_value = pair.partition("=")
        if key != URL_STOS_KEY or not sep:
            raise OpenRequestError(
                f"The pyre link may only contain {URL_STOS_KEY}=<path>, not '{pair}'.")
        try:
            values.append(unquote(raw_value, encoding="utf-8", errors="strict"))
        except UnicodeDecodeError as e:
            raise OpenRequestError(f"The path in the pyre link is not valid UTF-8: {e}") from e
    if len(values) != 1:
        raise OpenRequestError(
            f"The pyre link must contain {URL_STOS_KEY}=<path> exactly once: {url}")

    path = values[0]
    if path.lower().startswith(("http:", "https:", "file:", "ftp:")):
        raise OpenRequestError(
            "Pyre opens .stos files from a drive or network path only, not from a web address. "
            "A .stos names its images relative to its own folder, so a downloaded copy could "
            f"not find them: {path}")
    return validate_stos_path_syntax(path)


def stos_path_from_url(url: str, is_file: Callable[[str], bool] = os.path.isfile) -> str:
    """Parse a ``pyre://`` link and check its STOS file exists; return the normalized path."""
    return validate_stos_file(parse_pyre_url(url), is_file=is_file)


def check_url_argv(argv: Sequence[str]) -> None:
    """Reject a ``--url`` command line that carries anything besides the one link.

    The browser starts ``pyre.exe --url "<link>"``. If a link could close the quote, the extra
    words would reach Pyre as more arguments (``-stos``, ``-Source``); refuse them here,
    before argparse, so a link can only ever open its own ``.stos``.

    Raises:
        OpenRequestError: ``--url`` is present and the command line is not exactly
            ``[exe, '--url', link]`` or ``[exe, '--url=link']``.
    """
    args = list(argv[1:])
    if not any(a == URL_ARGUMENT or a.startswith(URL_ARGUMENT + "=") for a in args):
        return
    if len(args) == 2 and args[0] == URL_ARGUMENT:
        return
    if len(args) == 1 and args[0].startswith(URL_ARGUMENT + "="):
        return
    raise OpenRequestError(
        f"A pyre link must be the only argument ({URL_ARGUMENT} <link>); "
        "the command line had more, so nothing was opened.")


def resolve_startup_stos(
        stos_option: str | None,
        positional_path: str | None,
        url: str | None,
        is_file: Callable[[str], bool] = os.path.isfile,
) -> str | None:
    """Return the STOS path to open at startup from ``-stos``, a bare path or ``--url``.

    ``-stos`` keeps its old behaviour (path passed through unchecked). A bare path (Explorer
    double-click, or typed) may be relative; it must end in ``.stos`` and exist. A link is
    checked by :func:`stos_path_from_url`.

    Raises:
        OpenRequestError: More than one was given, or the path or link was rejected.
    """
    given = [v for v in (stos_option, positional_path, url) if v is not None]
    if len(given) > 1:
        raise OpenRequestError("Give one STOS file: -stos, a file path or a pyre link, not several.")
    if url is not None:
        return stos_path_from_url(url, is_file=is_file)
    if positional_path is not None:
        full = os.path.abspath(positional_path)
        if not full.lower().endswith(STOS_EXTENSION):
            raise OpenRequestError(f"Only .stos files can be opened this way: {positional_path}")
        if not is_file(full):
            raise OpenRequestError(f"The STOS file does not exist or cannot be reached:\n{full}")
        return full
    return stos_option
