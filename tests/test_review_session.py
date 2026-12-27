"""Review mode: pyre://review links, downloading a URL .stos with its images, restoring URLs, submitting."""

from __future__ import annotations

import http.server
import io
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from urllib.parse import parse_qs, quote

import pytest

from pyre import __version__, review_session
from pyre.open_request import OpenRequestError, is_review_url, parse_review_url
from pyre.review_session import (
    ReviewError,
    ReviewRequest,
    download_review,
    restore_urls,
    submit,
)

FILES = {"/a/s2.png": b"png-two", "/b/s1.png": b"png-one", "/a/mask.png": b"mask-two", "/b/mask.png": b"mask-one"}
RECEIVED: list[bytes] = []
POST_PATHS: list[str] = []  # request target of each POST, query string included
AUTH_SEEN: list[tuple[str, str | None]] = []  # (path, Authorization header) of each GET the test site served
SECRET = "test-secret-not-real-7f3a"


def stos_lines(paths: list[str]) -> str:
    return "\n".join([paths[0], paths[1], "0", "0", "1 1 100 100", "1 1 100 100",
                      "AffineTransform_double_2_2 vp 6 1 0 0 1 0 0 fp 2 50 50",
                      "two_user_supplied_masks:", paths[2], paths[3]]) + "\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        base = f"http://127.0.0.1:{self.server.server_port}"
        AUTH_SEEN.append((self.path, self.headers.get("Authorization")))
        if self.path == "/elsewhere":  # a redirect to another host name (same server, so the test can see it)
            self.send_response(302)
            self.send_header("Location", base.replace("127.0.0.1", "localhost") + "/a/s2.png")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/q.stos":
            body = stos_lines([base + p for p in ("/a/s2.png", "/b/s1.png", "/a/mask.png", "/b/mask.png")]).encode()
        elif self.path == "/start/rel.stos":  # served from its folder: images relative to it
            body = stos_lines(["../a/s2.png", r"..\b\s1.png", "../a/mask.png", "../b/mask.png"]).encode()
        elif self.path == "/start/unc.stos":
            body = stos_lines([r"\\storage2\Data\s2.png", "s1.png", "m.png", "m.png"]).encode()
        elif self.path in FILES:
            body = FILES[self.path]
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        POST_PATHS.append(self.path)
        RECEIVED.append(self.rfile.read(int(self.headers["Content-Length"])))
        code = {"/refuse": 400, "/expired": 401}.get(self.path.partition("?")[0], 200)
        body = b'{"error": "nope"}' if code != 200 else b'{"status": "answered"}'
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(autouse=True)
def no_real_sign_in(tmp_path, monkeypatch) -> Iterator[None]:
    """Every test gets an empty settings folder (never the user's review-client.json), no review_client.py
    environment variables, and an empty token cache."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.delenv(review_session.CLIENT_ID_ENV, raising=False)
    monkeypatch.delenv(review_session.CLIENT_SECRET_ENV, raising=False)
    monkeypatch.setattr(review_session, "_token", None)
    monkeypatch.setattr(review_session, "_logged_not_configured", False)
    yield


@pytest.fixture
def site() -> Iterator[str]:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_parse_review_url():
    stos, sub = "http://h:8097/blobs/ab.stos", "http://h:8097/api/questions/q000001/stos"
    url = f"pyre://review?stos={quote(stos, safe='')}&submit={quote(sub, safe='')}"
    assert is_review_url(url) and not is_review_url("pyre://open?stos=x")
    assert parse_review_url(url) == ReviewRequest(stos, sub)
    for bad in (f"pyre://review?stos={quote(stos, safe='')}",
                f"pyre://review?stos={quote('file:///c/x.stos', safe='')}&submit={quote(sub, safe='')}",
                f"pyre://review?stos={quote(stos, safe='')}&submit={quote(sub, safe='')}&x=1",
                f"pyre://review?stos={quote(stos, safe='')}&stos={quote(stos, safe='')}&submit={quote(sub, safe='')}",
                f"pyre://review?stos=http%3A%2F%2F&submit={quote(sub, safe='')}"):
        with pytest.raises(OpenRequestError):
            parse_review_url(bad)


def test_download_restore_and_submit(site, tmp_path):
    session = download_review(ReviewRequest(site + "/q.stos", site + "/answer"), root=str(tmp_path))
    names = sorted(os.listdir(session.folder))
    assert names == ["9_mask.png", "mask.png", "q.stos", "review.json", "s1.png", "s2.png"]
    with open(os.path.join(session.folder, "s2.png"), "rb") as f:
        assert f.read() == b"png-two"
    with open(session.local_stos, encoding="utf-8") as f:
        local = f.read()
    assert local == stos_lines(["s2.png", "s1.png", "mask.png", "9_mask.png"])

    urls = [site + p for p in ("/a/s2.png", "/b/s1.png", "/a/mask.png", "/b/mask.png")]
    # What Save STOS writes in the review folder: names (relative) or absolute paths, CRLF on Windows.
    saved = stos_lines(["s2.png", os.path.join(session.folder, "s1.png"), "mask.png", "9_mask.png"])
    assert restore_urls(saved.replace("\n", "\r\n"), session) == stos_lines(urls)
    with pytest.raises(ReviewError, match="not one of this review's images"):
        restore_urls(stos_lines(["other.png", "s1.png", "mask.png", "9_mask.png"]), session)
    with pytest.raises(ReviewError, match="not one of this review's images"):
        restore_urls(stos_lines([r"C:\elsewhere\s2.png", "s1.png", "mask.png", "9_mask.png"]), session)

    RECEIVED.clear()
    assert "answered" in submit(saved, session)
    assert RECEIVED == [stos_lines(urls).encode()]
    refused = download_review(ReviewRequest(site + "/q.stos", site + "/refuse"), root=str(tmp_path))
    with pytest.raises(ReviewError, match="nope"):
        submit(saved, refused)


def test_download_errors(site, tmp_path):
    with pytest.raises(ReviewError, match="HTTP 404"):
        download_review(ReviewRequest(site + "/missing.stos", site + "/answer"), root=str(tmp_path))
    with pytest.raises(ReviewError, match="drive or network path"):
        download_review(ReviewRequest(site + "/start/unc.stos", site + "/answer"), root=str(tmp_path))


def test_relative_lines_resolve_against_the_stos_url(site, tmp_path):
    session = download_review(ReviewRequest(site + "/start/rel.stos", site + "/answer"), root=str(tmp_path))
    with open(os.path.join(session.folder, "s1.png"), "rb") as f:
        assert f.read() == b"png-one"
    urls = [site + p for p in ("/a/s2.png", "/b/s1.png", "/a/mask.png", "/b/mask.png")]
    assert restore_urls(stos_lines(["s2.png", "s1.png", "mask.png", "9_mask.png"]), session) == stos_lines(urls)


def test_every_request_sends_pyre_user_agent(tmp_path, monkeypatch):
    """Cloudflare refuses urllib's default agent (403, error code 1010): downloads and the submit POST all carry
    "Pyre/<version>"."""
    base = "https://review.example/q"
    bodies = {base + "/q.stos": stos_lines([base + p for p in ("/s2.png", "/s1.png", "/m2.png", "/m1.png")]).encode()}
    sent: list[urllib.request.Request] = []

    class _Response(io.BytesIO):
        headers: dict[str, str]

        def __init__(self, body: bytes) -> None:
            super().__init__(body)
            self.headers = {}

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> _Response:
        sent.append(req)
        return _Response(bodies.get(req.full_url, b'{"status": "answered"}'))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    session = download_review(ReviewRequest(base + "/q.stos", base + "/answer"), root=str(tmp_path))
    submit(stos_lines(["s2.png", "s1.png", "m2.png", "m1.png"]), session)

    assert [r.get_method() for r in sent] == ["GET"] * 5 + ["POST"]
    assert review_session.USER_AGENT == f"Pyre/{__version__}"
    for r in sent:
        assert r.get_header("User-agent") == f"Pyre/{__version__}", r.full_url
    assert sent[-1].get_header("Content-type") == "application/x-stos"


@pytest.mark.graphical
def test_qt_open_and_submit(site, tmp_path, monkeypatch, caplog):
    """open_review downloads with its progress dialog; Submit to Review confirms, saves and posts."""
    from nornir_imageregistration.files.stosfile import StosFile
    from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

    from pyre.ui import review_mode

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(review_session, "review_root", lambda: str(tmp_path))
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append("warning: " + str(a[2])))
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append("info: " + str(a[2])))
    asked: list[str] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: asked.append(self.informativeText()) or 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: self.buttons()[0])  # "Submit"

    review_session.set_active_session(None)
    assert review_mode.open_review(ReviewRequest(site + "/missing.stos", site + "/answer"), None) is None
    assert shown.pop().startswith("warning: ") and review_session.active_session() is None

    local = review_mode.open_review(ReviewRequest(site + "/q.stos", site + "/answer"), None)
    assert local is not None and review_session.active_session().local_stos == local

    class _Window(QWidget):
        """The one StosWindow method submit_to_review uses."""
        def _build_stos_object_for_current_transform(self) -> StosFile:
            return StosFile.Load(local)

    RECEIVED.clear()
    review_mode.submit_to_review(_Window())
    assert shown.pop().startswith("info: Submitted to 127.0.0.1")
    urls = [site + p for p in ("/a/s2.png", "/b/s1.png", "/a/mask.png", "/b/mask.png")]
    assert RECEIVED == [stos_lines(urls).encode()]

    # A link with its own sign-in: posted exactly as the page wrote it, and the sign-in is not shown, logged or kept.
    caplog.set_level(logging.DEBUG)
    token = "eyJx.a-b_c+/=="
    for path in ("/api/questions/q000001/stos", "/expired"):
        target = f"{path}?t={quote(token, safe='')}"
        link = f"pyre://review?stos={quote(site + '/q.stos', safe='')}&submit={quote(site + target, safe='')}"
        local = review_mode.open_review(parse_review_url(link), None)
        review_mode.submit_to_review(_Window())
        assert POST_PATHS[-1] == target
    folder = review_session.active_session().folder
    assert shown[0].startswith("info: Submitted") and shown[1].startswith("warning: ")
    assert os.path.join(folder, "submitted.stos") in shown[1]
    assert os.path.isfile(os.path.join(folder, "submitted.stos"))
    assert review_session.review_client_path() not in shown[1]
    with open(os.path.join(folder, "review.json"), encoding="utf-8") as f:
        kept = f.read()
    assert "/expired" in kept
    for text in (*shown, *asked, caplog.text, kept):
        assert "eyJx" not in text
    review_session.set_active_session(None)


# ---- Sign-in (Identity client credentials; token endpoint mocked, never the real Identity) ----

REVIEW = "https://review.codepharm.net"
OTHER = "https://storage2.example/files"


class _FakeResponse(io.BytesIO):
    headers: dict[str, str]

    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.headers = {}


class _FakeNet:
    """Stands in for urllib.request.urlopen: a token endpoint handing out tok-1, tok-2, ... and a review site."""
    sent: list[urllib.request.Request]
    token_forms: list[dict[str, list[str]]]
    reject: Callable[[urllib.request.Request], str | None]  # WWW-Authenticate for a 401, or None to serve

    def __init__(self) -> None:
        self.sent = []
        self.token_forms = []
        self.reject = lambda req: None

    def __call__(self, req: urllib.request.Request, timeout: float) -> _FakeResponse:
        self.sent.append(req)
        if req.full_url == review_session.TOKEN_URL:
            assert isinstance(req.data, bytes)
            self.token_forms.append(parse_qs(req.data.decode()))
            n = len(self.token_forms)
            return _FakeResponse(json.dumps({"access_token": f"tok-{n}", "expires_in": 3600}).encode())
        challenge = self.reject(req)
        if challenge is not None:
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {"WWW-Authenticate": challenge},  # type: ignore[arg-type]
                                         io.BytesIO(b""))
        if req.full_url.endswith(".stos"):
            return _FakeResponse(stos_lines([REVIEW + "/blobs/s2.png", OTHER + "/s1.png",
                                             REVIEW + "/blobs/m2.png", OTHER + "/m1.png"]).encode())
        return _FakeResponse(b'{"status": "answered"}')

    def site_requests(self) -> list[urllib.request.Request]:
        return [r for r in self.sent if r.full_url != review_session.TOKEN_URL]


@pytest.fixture
def net(monkeypatch) -> _FakeNet:
    fake = _FakeNet()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def write_client_file(client_id: str = "pyre-review", secret: str = SECRET) -> str:
    path = review_session.review_client_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"client_id": client_id, "client_secret": secret}, f)
    return path


def bearer(req: urllib.request.Request) -> str | None:
    return req.get_header("Authorization")


def review_round(tmp_path) -> None:
    """Download a review whose images are on the review site and on another host, then submit it."""
    session = download_review(ReviewRequest(REVIEW + "/blobs/q.stos", REVIEW + "/api/questions/q1/stos"),
                              root=str(tmp_path / "review"))
    submit(stos_lines(["s2.png", "s1.png", "m2.png", "m1.png"]), session)


def test_client_file_sits_next_to_settings(tmp_path):
    from pyre.frozen_paths import user_settings_path

    path = review_session.review_client_path()
    assert path == os.path.join(str(tmp_path / "appdata"), "Nornir", "Pyre", "review-client.json")
    assert os.path.dirname(path) == os.path.dirname(user_settings_path())


def test_is_review_site():
    assert review_session.is_review_site("https://review.codepharm.net/api/questions/q1/stos")
    assert review_session.is_review_site("https://REVIEW.codepharm.net:443/blobs/x.png")
    assert review_session.is_review_site("http://192.168.0.6:8097/blobs/x.png")
    for url in ("http://review.codepharm.net/x", "https://review.codepharm.net:8443/x",
                "https://review.codepharm.net.evil.example/x", "http://192.168.0.6/x", "https://storage2.example/x",
                "http://192.168.0.6:bad/x"):
        assert not review_session.is_review_site(url), url


def test_without_credentials_no_authorization_and_one_info_line(tmp_path, net, caplog):
    caplog.set_level(logging.INFO, logger=review_session.__name__)
    review_round(tmp_path)
    review_round(tmp_path)
    assert net.token_forms == []
    assert all(bearer(r) is None for r in net.sent)
    lines = [r.getMessage() for r in caplog.records if "not configured" in r.getMessage()]
    assert len(lines) == 1 and review_session.review_client_path() in lines[0]


def test_signed_in_requests_carry_cached_bearer_only_on_review_site(tmp_path, net, caplog):
    caplog.set_level(logging.DEBUG)
    write_client_file()
    review_round(tmp_path)
    review_round(tmp_path)

    assert net.token_forms == [{"grant_type": ["client_credentials"], "scope": ["review.api"],
                                "client_id": ["pyre-review"], "client_secret": [SECRET]}]
    token_req = next(r for r in net.sent if r.full_url == review_session.TOKEN_URL)
    assert token_req.get_method() == "POST" and bearer(token_req) is None
    assert token_req.get_header("User-agent") == f"Pyre/{__version__}"
    for r in net.site_requests():
        if review_session.is_review_site(r.full_url):
            assert bearer(r) == "Bearer tok-1", r.full_url
            assert "Authorization" not in r.headers  # unredirected: never copied to a redirect target
        else:
            assert bearer(r) is None, r.full_url
    assert {r.full_url for r in net.site_requests() if bearer(r) is None} == {OTHER + "/s1.png", OTHER + "/m1.png"}
    assert SECRET not in caplog.text and "tok-1" not in caplog.text
    assert any("Signed in to the review site as client pyre-review" in r.getMessage() for r in caplog.records)


def test_environment_variables_when_no_file(tmp_path, net, monkeypatch):
    monkeypatch.setenv(review_session.CLIENT_ID_ENV, "env-client")
    monkeypatch.setenv(review_session.CLIENT_SECRET_ENV, SECRET)
    review_round(tmp_path)
    assert net.token_forms[0]["client_id"] == ["env-client"]
    write_client_file()  # the file wins over the environment
    monkeypatch.setattr(review_session, "_token", None)
    review_round(tmp_path)
    assert net.token_forms[1]["client_id"] == ["pyre-review"]


def test_token_refreshed_a_minute_before_expiry(tmp_path, net, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(review_session, "_clock", lambda: now[0])
    write_client_file()
    review_round(tmp_path)
    now[0] += 3600 - 61
    review_round(tmp_path)
    assert len(net.token_forms) == 1
    now[0] += 2  # 59 s left
    review_round(tmp_path)
    assert len(net.token_forms) == 2
    assert bearer(net.site_requests()[-1]) == "Bearer tok-2"


def test_invalid_token_refreshes_once_and_retries_once(tmp_path, net):
    write_client_file()
    rejected: list[str] = []

    def reject_tok1(req: urllib.request.Request) -> str | None:
        if bearer(req) == "Bearer tok-1":
            rejected.append(req.full_url)
            return 'Bearer error="invalid_token", error_description="The token expired"'
        return None

    net.reject = reject_tok1
    review_round(tmp_path)
    assert len(rejected) == 1 and len(net.token_forms) == 2
    review_requests = [r for r in net.site_requests() if review_session.is_review_site(r.full_url)]
    assert [bearer(r) for r in review_requests] == ["Bearer tok-1"] + ["Bearer tok-2"] * (len(review_requests) - 1)


def test_invalid_token_twice_fails_after_one_retry(tmp_path, net):
    write_client_file()
    net.reject = lambda req: 'Bearer error="invalid_token"' if bearer(req) else None
    with pytest.raises(ReviewError, match="HTTP 401"):
        review_round(tmp_path)
    assert len(net.token_forms) == 2 and len(net.site_requests()) == 2


def test_other_401_is_not_retried(tmp_path, net):
    write_client_file()
    net.reject = lambda req: 'Bearer error="insufficient_scope"'
    with pytest.raises(ReviewError, match="HTTP 401"):
        review_round(tmp_path)
    assert len(net.token_forms) == 1 and len(net.site_requests()) == 1


def test_401_without_sign_in_names_the_client_file(tmp_path, net):
    net.reject = lambda req: "Bearer"
    with pytest.raises(ReviewError) as info:
        review_round(tmp_path)
    assert review_session.review_client_path() in str(info.value)


def test_bad_client_file_and_identity_refusal_never_show_the_secret(tmp_path, net, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    path = review_session.review_client_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write('{"client_id": "pyre-review", "client_secret": "' + SECRET + '",}')  # trailing comma: not JSON
    with pytest.raises(ReviewError) as bad:
        review_round(tmp_path)
    assert path in str(bad.value) and SECRET not in str(bad.value) and bad.value.__cause__ is None

    write_client_file()

    def refuse(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {},  # type: ignore[arg-type]
                                     io.BytesIO(b'{"error": "invalid_client"}'))

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(ReviewError, match="refused client pyre-review \\(HTTP 400, invalid_client\\)") as refused:
        review_round(tmp_path)
    assert SECRET not in str(refused.value) and refused.value.__cause__ is None
    assert SECRET not in caplog.text


def test_token_not_forwarded_on_redirect_to_another_host(site, monkeypatch):
    """A real request: the review site redirects to another host name; the redirected GET has no Authorization."""
    port = int(site.rsplit(":", 1)[1])
    monkeypatch.setattr(review_session, "REVIEW_SITE_ORIGINS", frozenset({("http", "127.0.0.1", port)}))
    monkeypatch.setattr(review_session, "_fetch_token", lambda client_id, secret: ("tok-real", 1e18))
    write_client_file()
    AUTH_SEEN.clear()
    with review_session._open(site + "/elsewhere") as r:  # type: ignore[attr-defined]
        assert r.read() == b"png-two"
    assert AUTH_SEEN == [("/elsewhere", "Bearer tok-real"), ("/a/s2.png", None)]
