"""Qt side of review mode: download a review link with progress, and File > Submit to Review.

The logic (download, URL restore, POST) is :mod:`pyre.review_session`; this module only adds dialogs.
"""

from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlsplit

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMessageBox, QProgressDialog, QWidget

from pyre.common import save_stos_object
from pyre.review_session import (
    SUBMIT_FILE_NAME,
    ReviewError,
    ReviewRequest,
    ReviewSession,
    active_session,
    download_review,
    set_active_session,
    submit,
)

_log = logging.getLogger(__name__)


def open_review(request: ReviewRequest, parent: QWidget | None) -> str | None:
    """Download a review link's .stos, images and masks; return the local .stos to open, or None on failure."""
    dialog = QProgressDialog("Downloading the review .stos…", "Cancel", 0, 0, parent)
    dialog.setWindowTitle("Pyre review")
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setMinimumDuration(0)
    dialog.show()

    def progress(name: str, done: int, total: int | None) -> bool:
        if total:
            dialog.setMaximum(total >> 10)
            dialog.setValue(min(done, total) >> 10)
        dialog.setLabelText(f"Downloading {name}: {done / 1e6:.1f} MB" + (f" of {total / 1e6:.1f}" if total else ""))
        QApplication.processEvents()
        return not dialog.wasCanceled()

    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        session = download_review(request, progress)
    except (ReviewError, OSError) as e:
        _log.warning("Review download failed: %s", e)
        QApplication.restoreOverrideCursor()
        dialog.close()
        QMessageBox.warning(parent, "Could Not Open Review", f"{e}\n\nPyre will start with the previous session.")
        return None
    QApplication.restoreOverrideCursor()
    dialog.close()
    set_active_session(session)
    _log.info("Review mode: %s -> %s (submit to %s)", request.stos_url, session.local_stos,
              request.submit_url_shown)
    return session.local_stos


def submit_to_review(window: Any) -> None:
    """File > Submit to Review: send the registration on screen to the review site as this question's answer.

    *window* is a StosWindow (it builds the .stos the way Save STOS does).
    """
    session: ReviewSession | None = active_session()
    if session is None:
        return
    host = urlsplit(session.request.submit_url).netloc
    box = QMessageBox(window)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Submit to Review")
    box.setText(f"Send the registration on screen to {host} as the answer to this review?")
    box.setInformativeText(f"{session.request.submit_url_shown}\n\nA later submit replaces this answer.")
    send = box.addButton("Submit", QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    if box.clickedButton() is not send:
        return
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        path = os.path.join(session.folder, SUBMIT_FILE_NAME)
        save_stos_object(window._build_stos_object_for_current_transform(), path)
        with open(path, encoding="utf-8") as f:
            reply = submit(f.read(), session)
    except (ReviewError, ValueError, OSError) as e:
        QApplication.restoreOverrideCursor()
        _log.warning("Submit to Review failed: %s", e)
        QMessageBox.warning(window, "Submit to Review failed", str(e))
        return
    QApplication.restoreOverrideCursor()
    _log.info("Submitted to review %s: %s", session.request.submit_url_shown, reply[:200])
    QMessageBox.information(window, "Submit to Review", f"Submitted to {host}. The review site has the answer.")
