"""Colours for control-point glyphs and mesh lines, with an opt-in colour-blind palette.

The composite view shows the source image in magenta and the target in green. The default
glyph ring and mesh lines are yellow, which deuteranopes and protanopes see as almost the same
colour as the green target (Docs RC, 2026-12-07). With ``UISettings.colorblind_display`` on,
idle glyphs get an opaque white ring with a black outline and crosshair, selected glyphs the
reverse (black ring, white outline), and mesh lines are drawn white. White and black were the
candidates that stayed far from both channels under simulated deuteranopia, protanopia and
tritanopia (``connectomes-docs/media/scripts/colorblind_check.py``); the numbers are in the
nornir-pyre commit that added this module. With the setting off nothing changes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

#: Mesh line colour (RGBA, 0-1) with the colour-blind display off. Unchanged since before the mode.
MESH_LINE_COLOR_DEFAULT: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 1.0)
#: Mesh line colour with the colour-blind display on.
MESH_LINE_COLOR_COLORBLIND: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

#: Ring fill and outline (RGB, 0-255) of idle and selected glyphs in the colour-blind display.
IDLE_FILL_COLORBLIND: tuple[int, int, int] = (255, 255, 255)
IDLE_OUTLINE_COLORBLIND: tuple[int, int, int] = (0, 0, 0)
SELECTED_FILL_COLORBLIND: tuple[int, int, int] = (0, 0, 0)
SELECTED_OUTLINE_COLORBLIND: tuple[int, int, int] = (255, 255, 255)

# Alpha of the ring fill in Point.png; the colour-blind ring is scaled from it to opaque.
_POINT_PNG_FILL_ALPHA = 168


def colorblind_display_enabled(settings: object) -> bool:
    """True when ``settings.ui.colorblind_display`` is set.

    Takes any object so an unwired dependency-injection marker (headless tests) reads as off.
    """
    ui = getattr(settings, "ui", None)
    return bool(getattr(ui, "colorblind_display", False))


def mesh_line_color(colorblind: bool) -> tuple[float, float, float, float]:
    """RGBA colour for triangulation mesh lines."""
    return MESH_LINE_COLOR_COLORBLIND if colorblind else MESH_LINE_COLOR_DEFAULT


def point_glyph_masks(idle_rgba: NDArray[np.uint8]) -> tuple[NDArray[np.bool_], NDArray[np.bool_],
                                                              NDArray[np.bool_]]:
    """Split ``Point.png`` into its ring fill, red outline and dark crosshair pixel masks.

    ``SelectedPoint.png`` has the same geometry with a blue ring, so the masks from the idle
    glyph apply to both.
    """
    rgb = idle_rgba[..., :3].astype(np.int16)
    visible = idle_rgba[..., 3] > 0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    fill = visible & (red > 200) & (green > 200) & (blue < 100)
    outline = visible & ~fill & (red - green > 100)
    crosshair = visible & ~fill & ~outline
    return fill, outline, crosshair


def colorblind_point_glyph(glyph_rgba: NDArray[np.uint8],
                           masks: tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]],
                           fill_rgb: tuple[int, int, int],
                           outline_rgb: tuple[int, int, int]) -> NDArray[np.uint8]:
    """Recolour a point glyph: ring to ``fill_rgb`` (opaque), outline and crosshair to ``outline_rgb``.

    Alpha is kept for the outline and crosshair; the ring's alpha is scaled so its solid part
    becomes opaque while its anti-aliased edge stays soft.
    """
    fill, outline, crosshair = masks
    out = np.array(glyph_rgba, dtype=np.uint8, copy=True)
    out[fill, :3] = fill_rgb
    fill_alpha = out[fill, 3].astype(np.float32) * (255.0 / _POINT_PNG_FILL_ALPHA)
    out[fill, 3] = np.clip(np.rint(fill_alpha), 0, 255).astype(np.uint8)
    out[outline | crosshair, :3] = outline_rgb
    return out


def colorblind_point_glyphs(idle_rgba: NDArray[np.uint8],
                            selected_rgba: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Return the colour-blind (idle, selected) glyph images built from the default ones."""
    masks = point_glyph_masks(idle_rgba)
    idle = colorblind_point_glyph(idle_rgba, masks, IDLE_FILL_COLORBLIND, IDLE_OUTLINE_COLORBLIND)
    selected = colorblind_point_glyph(selected_rgba, masks, SELECTED_FILL_COLORBLIND,
                                      SELECTED_OUTLINE_COLORBLIND)
    return idle, selected
