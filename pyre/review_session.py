"""Review mode: open a .stos from the review site and submit the registration back to it.

The review site's "Open in Pyre" link is ``pyre://review?stos=<url>&submit=<url>`` (both percent-encoded http(s)
URLs). Pyre downloads the .stos and every image and mask it names by URL into
``%LOCALAPPDATA%\\Nornir\\Pyre\\review\\<key>\\``, writes a local copy naming the downloads, and opens that copy the
way File > Open does. Saving (Ctrl+S) works as usual. **File > Submit to Review** sends the current registration to
the submit URL as a .stos whose image and mask lines are the original URLs again; the site records it as the answer.

James (2026-12-01): "Pyre should pull images+masks from any HTTP/S URL. The .stos files should come from a URL
provided by the session requesting manual registration. The resulting .stos file should be injected in the answer
message."

Sign-in: requests to the review site carry a bearer token for Pyre's own Identity client ("pyre-review", approved by
James 2026-12-10), from the client-credentials flow (as review-kit's ``client/review_client.py`` ``token()``). The
client id and secret are in ``review-client.json`` next to Pyre's settings.json (:func:`review_client_path`), else in
review_client.py's ``REVIEW_KIT_CLIENT_ID`` / ``REVIEW_KIT_CLIENT_SECRET``. Without either, requests go without a
token, as before. The secret and the token are never logged or shown.

A signed-in person's link carries its own sign-in for this one question in the submit URL's query string (James,
2026-12-27). The URL is POSTed exactly as given; logs, dialogs and review.json get it without the query
(:attr:`ReviewRequest.submit_url_shown`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import posixpath
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit

from pyre import __version__
from pyre.frozen_paths import user_data_dir

URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_ABSOLUTE_PATH = re.compile(r"^([A-Za-z]:|[\\/]{2})")
ROLES = {0: "control image", 1: "mapped image", 8: "control mask", 9: "mapped mask"}
SESSION_FILE = "review.json"
SUBMIT_FILE_NAME = "submitted.stos"  # the registration last sent, or tried, in the review folder
# Download caps and the request timeout protect Pyre from a bad link. PROVISIONAL: set with review
# mode (ef02f18) without a recorded source; the largest .stos and image the review site serves would settle them.
_MAX_STOS_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_BYTES = 4 * 1024 * 1024 * 1024
_CHUNK = 1024 * 1024
_TIMEOUT_S = 60
# Cloudflare's Browser Integrity Check refuses urllib's default "Python-urllib/x.y" (403, error code 1010) on
# review.codepharm.net, so every request goes through _urlopen with this agent.
USER_AGENT = f"Pyre/{__version__}"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\-]+")

# Sign-in (agent-hub review-kit README "Sign-in").
TOKEN_URL = "https://identity.codepharm.net:5001/connect/token"
TOKEN_SCOPE = "review.api"
CLIENT_FILE_NAME = "review-client.json"
CLIENT_ID_ENV = "REVIEW_KIT_CLIENT_ID"  # review_client.py's names; used when review-client.json is absent
CLIENT_SECRET_ENV = "REVIEW_KIT_CLIENT_SECRET"
# Only the review site gets the token; images on other hosts (storage2, rogue1) never see it, whatever a link names.
REVIEW_SITE_ORIGINS = frozenset({("https", "review.codepharm.net", 443), ("http", "192.168.0.6", 8097)})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_REFRESH_MARGIN_S = 60.0  # refresh this long before the token expires
_clock: Callable[[], float] = time.monotonic
_token_lock = threading.Lock()
_token: tuple[str, float] | None = None  # (access token, _clock() when it expires)
_logged_not_configured = False
_log = logging.getLogger(__name__)

# Progress callback: (file name, bytes so far, total bytes or None). Returns False to cancel.
Progress = Callable[[str, int, "int | None"], bool]


class ReviewError(Exception):
    """A review download or submit failed; the message is shown to the user."""


@dataclass(frozen=True)
class ReviewRequest:
    """The two URLs of a ``pyre://review`` link."""
    stos_url: str
    submit_url: str

    @property
    def submit_url_shown(self) -> str:
        """The submit URL without its query string, which can hold a sign-in: for logs, dialogs and files."""
        return urlsplit(self.submit_url)._replace(query="", fragment="").geturl()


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


def review_client_path() -> str:
    """The per-user file with Pyre's review-site client id and secret, next to Pyre's settings.json."""
    return os.path.join(user_data_dir(), CLIENT_FILE_NAME)


def is_review_site(url: str) -> bool:
    """True if *url* is on the review site, the only host Pyre sends its sign-in token to."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port or _DEFAULT_PORTS.get(scheme)
    except ValueError:
        return False
    return (scheme, parts.hostname or "", port) in REVIEW_SITE_ORIGINS


def _client_credentials() -> tuple[str, str] | None:
    """(client id, secret) from review-client.json, else from review_client.py's environment variables, else None.

    Raises:
        ReviewError: review-client.json exists but does not hold both values.
    """
    global _logged_not_configured
    path = review_client_path()
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            client_id, secret = data["client_id"], data["client_secret"]
        except (OSError, ValueError, KeyError, TypeError):
            client_id = secret = None
        if not (isinstance(client_id, str) and client_id and isinstance(secret, str) and secret):
            # No detail from the parser: a JSON error can carry the file's text, secret included.
            raise ReviewError(f'Review sign-in: {path} must be JSON with "client_id" and "client_secret".')
        return client_id, secret
    client_id, secret = os.environ.get(CLIENT_ID_ENV), os.environ.get(CLIENT_SECRET_ENV)
    if client_id and secret:
        return client_id, secret
    if not _logged_not_configured:
        _logged_not_configured = True
        _log.info('Review sign-in is not configured, so review-site requests go without it. To sign in, put '
                  '{"client_id": "pyre-review", "client_secret": "..."} in %s', path)
    return None


def _identity_error(e: urllib.error.HTTPError) -> str:
    """The OAuth "error" code in Identity's refusal (e.g. invalid_client), or ""."""
    try:
        error = json.loads(e.read(4096)).get("error")
    except (OSError, ValueError, AttributeError):
        return ""
    return f", {error}" if isinstance(error, str) and _SAFE_NAME.sub("", error) == error else ""


def _fetch_token(client_id: str, secret: str) -> tuple[str, float]:
    """A new access token from Identity's client-credentials flow, with the _clock() time it expires.

    Raises:
        ReviewError: Identity refused or could not be reached; the message names the client, never the secret.
    """
    body = urlencode({"grant_type": "client_credentials", "scope": TOKEN_SCOPE,
                      "client_id": client_id, "client_secret": secret}).encode()
    try:
        response = _urlopen(TOKEN_URL, body, {"Content-Type": "application/x-www-form-urlencoded"}, "POST", None)
        with response as r:  # type: ignore[attr-defined]
            reply = json.loads(r.read())
        access_token, expires_in = reply["access_token"], float(reply.get("expires_in", 3600))
        if not isinstance(access_token, str) or not access_token:
            raise ValueError("no access_token")
    except urllib.error.HTTPError as e:
        detail = _identity_error(e)
        e.close()
        raise ReviewError(f"Review sign-in: Identity refused client {client_id} (HTTP {e.code}{detail}). "
                          f"Check {review_client_path()}.") from None
    except urllib.error.URLError as e:
        raise ReviewError(f"Review sign-in: could not reach Identity at {TOKEN_URL} ({e.reason}).") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ReviewError(f"Review sign-in: Identity at {TOKEN_URL} did not return a token.") from None
    _log.info("Signed in to the review site as client %s (token valid %.0f s)", client_id, expires_in)
    return access_token, _clock() + expires_in


def _bearer_token() -> str | None:
    """The cached access token, refreshed about a minute before it expires; None if sign-in is not configured."""
    global _token
    with _token_lock:
        if _token is not None and _token[1] - _REFRESH_MARGIN_S > _clock():
            return _token[0]
        _token = None
        credentials = _client_credentials()
        if credentials is None:
            return None
        _token = _fetch_token(*credentials)
        return _token[0]


def _drop_token() -> None:
    """Forget the cached token (the review site stopped accepting it)."""
    global _token
    with _token_lock:
        _token = None


def _urlopen(url: str, data: bytes | None, headers: dict[str, str] | None, method: str | None,
             token: str | None) -> object:
    """Open *url* with Pyre's User-Agent and, if *token* is given, the bearer token; every HTTP request Pyre makes
    goes through here."""
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={**(headers or {}), "User-Agent": USER_AGENT})
    if token is not None:
        # Unredirected: urllib copies ordinary headers to wherever a redirect points; the token stays on this URL.
        req.add_unredirected_header("Authorization", "Bearer " + token)
    return urllib.request.urlopen(req, timeout=_TIMEOUT_S)


def _request(url: str, data: bytes | None = None, headers: dict[str, str] | None = None,
             method: str | None = None) -> object:
    """Open *url*, signed in if it is on the review site.

    A 401 whose WWW-Authenticate says invalid_token (the site no longer accepts the cached token) drops the cached
    token and retries once with a new one.

    Raises:
        ReviewError: Sign-in is configured but failed.
    """
    token = _bearer_token() if is_review_site(url) else None
    try:
        return _urlopen(url, data, headers, method, token)
    except urllib.error.HTTPError as e:
        if token is None or e.code != 401 or "invalid_token" not in (e.headers.get("WWW-Authenticate") or ""):
            raise
        e.close()
    _drop_token()
    return _urlopen(url, data, headers, method, _bearer_token())


def _sign_in_hint(url: str, code: int) -> str:
    """A pointer to review-client.json when the review site turned a request away for want of sign-in."""
    if code != 401 or not is_review_site(url):
        return ""
    return f"\n\nThe review site needs Pyre to sign in: put Pyre's client id and secret in\n{review_client_path()}"


def _submit_hint(session: ReviewSession, code: int) -> str:
    """What to do when the site turned a submit away for want of sign-in."""
    url = session.request.submit_url
    if code != 401 or not urlsplit(url).query:
        return _sign_in_hint(url, code)
    # The link's own sign-in expires. Opening the question again rewrites the local .stos, not the submitted copy.
    return ("\n\nThe link's sign-in has probably expired. Your registration is kept in\n"
            f"{os.path.join(session.folder, SUBMIT_FILE_NAME)}\n"
            "Sign in to the review site, reload the question and click Open in Pyre again. Then open that file with "
            "File > Open and submit it.")


def _open(url: str) -> object:
    """GET *url*; download failures become ReviewError."""
    try:
        return _request(url)
    except urllib.error.HTTPError as e:
        raise ReviewError(f"Download failed (HTTP {e.code}):\n{url}{_sign_in_hint(url, e.code)}") from e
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
        json.dump({"stos_url": request.stos_url, "submit_url": request.submit_url_shown,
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
        raise ReviewError(f"The review site refused the .stos (HTTP {e.code}):\n{detail}"
                          f"{_submit_hint(session, e.code)}") from e
    except (OSError, ValueError) as e:
        raise ReviewError(f"Could not reach the review site ({e}):\n{session.request.submit_url_shown}") from e
