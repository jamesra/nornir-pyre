"""Tear lines saved beside their ``.stos`` as ``<name>.stos.tears.json``.

A separate file because the tears are display only: text added to the ``.stos`` itself would change its checksum, and
the pipelines would rebuild everything made from it. They pick up files by the ``.stos`` ending, so they ignore this one.

``space`` says which image a line was drawn on: ``source`` is the mapped image, ``target`` the control image. Points are
(Y, X) pixels of that image at the resolution the ``.stos`` uses.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import numpy as np

from pyre.mesh_tears import Tear
from pyre.space import Space

SCHEMA = "pyre.tears/1"
_SPACE_NAMES = {Space.Source: "source", Space.Target: "target"}


def tears_path(stos_path: str) -> str:
    return stos_path + ".tears.json"


def save_tears(stos_path: str, tears: Sequence[Tear]) -> None:
    """Write the sidecar of *stos_path*, or remove it when there are no tears.

    Raises:
        OSError: The folder cannot be written.
    """
    path = tears_path(stos_path)
    if not tears:
        if os.path.exists(path):
            os.remove(path)
        return
    lines = [{"space": _SPACE_NAMES[tear.space], "points_yx": np.round(tear.points, 2).tolist()} for tear in tears]
    part = path + ".part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump({"schema": SCHEMA, "tears": lines}, f)
    os.replace(part, path)


def load_tears(stos_path: str) -> tuple[Tear, ...]:
    """The tears saved for *stos_path*; empty when it has no sidecar.

    Raises:
        OSError: The sidecar cannot be read.
        ValueError: It is not a tears file this version understands.
    """
    path = tears_path(stos_path)
    if not os.path.exists(path):
        return ()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} file")
    spaces = {name: space for space, name in _SPACE_NAMES.items()}
    try:
        tears = tuple(Tear(spaces[line["space"]], np.array(line["points_yx"], dtype=np.float64))
                      for line in data["tears"])
    except (KeyError, TypeError) as e:
        raise ValueError(f"{path} has a malformed tear: {e!r}") from e
    if any(tear.points.ndim != 2 or tear.points.shape[1] != 2 or len(tear.points) < 2
           or not np.all(np.isfinite(tear.points)) for tear in tears):
        raise ValueError(f"{path} has a tear without at least two (Y, X) points")
    return tears
