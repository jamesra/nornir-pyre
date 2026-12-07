"""Review mode: open a .stos from the review site and submit the registration back to it.

The review site's "Open in Pyre" link is ``pyre://review?stos=<url>&submit=<url>`` (both percent-encoded http(s)
URLs). Pyre downloads the .stos and every image and mask it names by URL into
``%LOCALAPPDATA%\\Nornir\\Pyre\\review\\<key>\\``, writes a local copy naming the downloads, and opens that copy the
way File > Open does. Saving (Ctrl+S) works as usual. **File > Submit to Review** sends the current registration to
the submit URL as a .stos whose image and mask lines are the original URLs again; the site records it as the answer.

James (2026-12-01): "Pyre should pull images+masks from any HTTP/S URL. The .stos files should come from a URL
provided by the session requesting manual registration. The resulting .stos file should be injected in the answer
message."
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote, unquote, urljoin, urlsplit

from pyre import __version__
from pyre.frozen_paths import user_data_dir

URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_ABSOLUTE_PATH = re.compile(r"^([A-Za-z]:|[\\/]{2})")
ROLES = {0: "control image", 1: "mapped image", 8: "control mask", 9: "mapped mask"}
SESSION_FILE = "review.json"
_MAX_STOS_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_BYTES = 4 * 1024 * 1024 * 1024
_CHUNK = 1024 * 1024
_TIMEOUT_S = 60
# Cloudflare's Browser Integrity Check refuses urllib's default "Python-urllib/x.y" (403, error code 1010) on
# review.codepharm.net, so every request goes through _request with this agent.
USER_AGENT = f"Pyre/{__version__}"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\-]+")

# Progress callback: (file name, bytes so far, total bytes or None). Returns False to cancel.
Progress = Callable[[str, int, "int | None"], bool]


class ReviewError(Exception):
    """A review download or submit failed; the message is shown to the user."""


@dataclass(frozen=True)
class ReviewRequest:
    """The two URLs of a ``pyre://review`` link."""
    stos_url: str
    submit_url: str


@dataclass(frozen=True)
class ReviewSession:
    """A downloaded review .stos: where its local copy is and where to submit it."""
    request: ReviewRequest
    folder: str
    local_stos: str
    url_by_local_name: dict[str, str]


_active: ReviewSession | None = None


def active_session() -> ReviewSession | None:
    """The review this Pyre was started for, or None."""
    return _active


def set_active_session(session: ReviewSession | None) -> None:
    """Make *session* the one File > Submit to Review sends to."""
    global _active
    _active = session


def review_root() -> str:
    """Folder holding one subfolder per review link."""
    local = os.environ.get("LOCALAPPDATA")
    base = os.path.join(local, "Nornir", "Pyre") if local else user_data_dir()
    return os.path.join(base, "review")


def stos_path_lines(lines: list[str]) -> list[int]:
    """Indexes of a .stos file's image and mask lines (as nornir_imageregistration StosFile.Load reads them)."""
    if len(lines) < 7:
        raise ReviewError("The downloaded file is not a .stos (fewer than 7 lines).")
    out = [0, 1]
    if len(lines) > 9 and lines[7].strip() == "two_user_supplied_masks:":
        out += [8, 9]
    elif len(lines) > 8:
        out += [8] + ([9] if len(lines) > 9 else [])
    return out


def resolve_line(line: str, stos_url: str, role: str) -> str:
    """The URL of an image or mask line: an http(s) URL as is, or a path relative to the .stos URL (a .stos served from
    its own folder, e.g. storage2's https, names its images relative to itself). The review site resolves it the same
    way.

    Raises:
        ReviewError: The line is a drive or network path, which cannot be fetched over http.
    """
    if URL_RE.match(line):
        return line
    if not line or _ABSOLUTE_PATH.match(line):
        raise ReviewError(f"The review .stos names its {role} by a drive or network path, not a URL or a path "
                          f"relative to the .stos:\n{line}")
    return urljoin(stos_url, quote(line.replace("\\", "/")))


def _url_file_name(url: str) -> str:
    """A safe local file name from the last part of *url*'s path."""
    name = _SAFE_NAME.sub("_", unquote(posixpath.basename(urlsplit(url).path))).strip("._")
    return name or "image"


def _request(url: str, data: bytes | None = None, headers: dict[str, str] | None = None,
             method: str | None = None) -> object:
    """Open *url* with Pyre's User-Agent; every HTTP request Pyre makes goes through here."""
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={**(headers or {}), "User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=_TIMEOUT_S)


def _open(url: str) -> object:
    """GET *url*; download failures become ReviewError."""
    try:
        return _request(url)
    except urllib.error.HTTPError as e:
        raise ReviewError(f"Download failed (HTTP {e.code}):\n{url}") from e
    except (OSError, ValueError) as e:
        raise ReviewError(f"Download failed ({e}):\n{url}") from e


def _download(url: str, dest: str, progress: Progress | None) -> None:
    """Stream *url* to *dest* (via a .part file)."""
    name = os.path.basename(dest)
    part = dest + ".part"
    with _open(url) as r:  # type: ignore[attr-defined]
        total = r.headers.get("Content-Length")
        total_n = int(total) if total and total.isdigit() else None
        done = 0
        with open(part, "wb") as f:
            while True:
                chunk = r.read(_CHUNK)
                if not chunk:
                    break
                done += len(chunk)
                if done > _MAX_IMAGE_BYTES:
                    raise ReviewError(f"{url} is larger than {_MAX_IMAGE_BYTES >> 30} GB.")
                f.write(chunk)
                if progress is not None and progress(name, done, total_n) is False:
                    raise ReviewError("Download cancelled.")
    os.replace(part, dest)


def download_review(request: ReviewRequest, progress: Progress | None = None,
                    root: str | None = None) -> ReviewSession:
    """Download the review .stos and its images and masks; write a local copy that names the downloads.

    Files already in the folder are reused (review links name content that does not change; the site's own blobs
    are named by their hash). The .stos itself is always downloaded again.
    """
    key = hashlib.sha256(request.stos_url.encode("utf-8")).hexdigest()[:16]
    folder = os.path.join(root or review_root(), key)
    os.makedirs(folder, exist_ok=True)

    with _open(request.stos_url) as r:  # type: ignore[attr-defined]
        raw = r.read(_MAX_STOS_BYTES + 1)
    if len(raw) > _MAX_STOS_BYTES:
        raise ReviewError(f"The .stos is larger than {_MAX_STOS_BYTES >> 20} MB:\n{request.stos_url}")
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as e:
        raise ReviewError(f"The .stos is not UTF-8 text:\n{request.stos_url}") from e

    url_by_local_name: dict[str, str] = {}
    local_name_by_url: dict[str, str] = {}
    for i in stos_path_lines(lines):
        url = resolve_line(lines[i].strip(), request.stos_url, ROLES[i])
        name = local_name_by_url.get(url)
        if name is None:
            name = _url_file_name(url)
            if name in url_by_local_name:  # two URLs with the same file name
                name = f"{i}_{name}"
            local_name_by_url[url] = name
            url_by_local_name[name] = url
            dest = os.path.join(folder, name)
            if not os.path.isfile(dest):
                _download(url, dest, progress)
        lines[i] = name

    local_stos = os.path.join(folder, _url_file_name(request.stos_url))
    if not local_stos.lower().endswith(".stos"):
        local_stos += ".stos"
    with open(local_stos, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, SESSION_FILE), "w", encoding="utf-8") as f:
        json.dump({"stos_url": request.stos_url, "submit_url": request.submit_url,
                   "local_stos": local_stos, "url_by_local_name": url_by_local_name}, f, indent=1)
    return ReviewSession(request, folder, local_stos, url_by_local_name)


def restore_urls(stos_text: str, session: ReviewSession) -> str:
    """*stos_text* (saved in the review folder) with each image and mask line set back to its URL.

    Raises:
        ReviewError: An image or mask is not one of the review's downloads (another image was opened).
    """
    lines = stos_text.splitlines()
    for i in stos_path_lines(lines):
        value = lines[i].strip()
        local = os.path.normcase(os.path.normpath(os.path.join(session.folder, value)))
        name = os.path.basename(local)
        if os.path.dirname(local) != os.path.normcase(os.path.normpath(session.folder)) \
                or name not in {os.path.normcase(n) for n in session.url_by_local_name}:
            raise ReviewError(
                f"The {ROLES[i]} is not one of this review's images, so it cannot be submitted:\n{value}\n\n"
                "Submit only the pair the review link opened.")
        lines[i] = next(u for n, u in session.url_by_local_name.items() if os.path.normcase(n) == name)
    return "\n".join(lines) + "\n"


def submit(stos_text: str, session: ReviewSession) -> str:
    """POST the .stos (URLs restored) to the review's submit URL; return the server's reply text."""
    body = restore_urls(stos_text, session).encode("utf-8")
    try:
        with _request(session.request.submit_url, data=body, method="POST",  # type: ignore[attr-defined]
                      headers={"Content-Type": "application/x-stos"}) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        raise ReviewError(f"The review site refused the .stos (HTTP {e.code}):\n{detail}") from e
    except (OSError, ValueError) as e:
        raise ReviewError(f"Could not reach the review site ({e}):\n{session.request.submit_url}") from e
