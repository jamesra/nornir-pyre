"""Review mode: pyre://review links, downloading a URL .stos with its images, restoring URLs, submitting."""

from __future__ import annotations

import http.server
import io
import os
import threading
import urllib.request
from collections.abc import Iterator
from urllib.parse import quote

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


def stos_lines(paths: list[str]) -> str:
    return "\n".join([paths[0], paths[1], "0", "0", "1 1 100 100", "1 1 100 100",
                      "AffineTransform_double_2_2 vp 6 1 0 0 1 0 0 fp 2 50 50",
                      "two_user_supplied_masks:", paths[2], paths[3]]) + "\n"


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        base = f"http://127.0.0.1:{self.server.server_port}"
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
        RECEIVED.append(self.rfile.read(int(self.headers["Content-Length"])))
        code = 400 if self.path == "/refuse" else 200
        body = b'{"error": "nope"}' if code == 400 else b'{"status": "answered"}'
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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
def test_qt_open_and_submit(site, tmp_path, monkeypatch):
    """open_review downloads with its progress dialog; Submit to Review confirms, saves and posts."""
    from nornir_imageregistration.files.stosfile import StosFile
    from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

    from pyre.ui import review_mode

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(review_session, "review_root", lambda: str(tmp_path))
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: shown.append("warning: " + str(a[2])))
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append("info: " + str(a[2])))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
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
    review_session.set_active_session(None)
