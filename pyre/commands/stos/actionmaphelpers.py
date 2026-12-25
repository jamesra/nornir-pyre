from __future__ import annotations

from collections.abc import Callable, Iterable

from PyQt6.QtCore import Qt

from nornir_imageregistration import PointLike
from pyre.interfaces.action import ControlPointAction, ControlPointActionResult
from pyre.selection_event_data import InputEvent, InputModifiers, SelectionEventData
from pyre.viewmodels.controlpointmap import ControlPointMap


def find_control_point_interactions(
        control_point_map: ControlPointMap, world_position: PointLike, search_radius: float, scale: float
) -> set[int]:
    """Return the nearest control point within twice the on-screen glyph extent.

    Glyphs are a ±0.5 quad scaled by ``search_radius * scale`` (``scale`` is
    ``1/camera.scale``), so the visual half-extent is ``0.5 * search_radius * scale``.
    The hit radius is double that: a press just outside the glyph should still pick
    the point rather than fall through to box select.
    """
    return control_point_map.find_nearest_within(world_position, search_radius * scale)  # type: ignore[arg-type]


def drag_translate_interactions(
        event: SelectionEventData,
        interactions: set[int]) -> set[int]:
    """Keep a point-pick during drag. Empty-space drags start region select instead of translate."""
    if event.input != InputEvent.Drag:
        return interactions
    return interactions


def is_selected_glyph_group_press(
        event: SelectionEventData,
        interactions: set[int]) -> bool:
    """True when a no-modifier left press hits a point already in the selection.

    Defer REPLACE_SELECTION so click-drag can TRANSLATE the whole group; a
    click without drag still replaces selection on release.
    """
    if not interactions or not event.NoModifierKeys:
        return False
    existing = event.existing_selections or ()
    return bool(interactions & set(existing))


def resolve_space_register_action(
        event: SelectionEventData, interactions: set[int]
) -> ControlPointActionResult | None:
    if event.IsKeyboardInput and event.input == InputEvent.Press and event.keycode == Qt.Key.Key_Space:
        action = ControlPointAction.REGISTER_ALL if event.IsShiftPressed else ControlPointAction.REGISTER
        selected = set(event.existing_selections or ())
        return ControlPointActionResult(action, selected | interactions)
    return None


def middle_click_create_action(event: SelectionEventData) -> ControlPointActionResult | None:
    """Middle-click creates a control point at the cursor with no keyboard modifiers."""
    if not event.IsMouseInput or event.input != InputEvent.Press:
        return None
    if not event.IsMiddleMousePressed or not event.NoModifierKeys:
        return None
    return ControlPointActionResult(ControlPointAction.CREATE, set())


def resolve_delete_key_action(
        event: SelectionEventData,
        interactions: set[int],
        can_delete_fn: Callable[[SelectionEventData, set[int]], bool],
) -> ControlPointActionResult | None:
    """Delete/Backspace deletes the current selection when the mesh would keep at least three points."""
    if not event.IsKeyboardInput or event.input != InputEvent.Press:
        return None
    if event.keycode not in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
        return None
    if not event.existing_selections:
        return None
    if not can_delete_fn(event, set()):
        return None
    return ControlPointActionResult(ControlPointAction.DELETE, set(event.existing_selections))


def points_to_delete(selected: Iterable[int], clicked: Iterable[int]) -> set[int]:
    """Rows a delete removes: the selection when the click is on a selected point (or there is
    no click, e.g. the Delete key), otherwise only the clicked points.

    A new point is left selected, so merging the selection into every delete removed it
    along with the point the user clicked.
    """
    selected = set(selected)
    clicked = set(clicked)
    if not clicked or clicked & selected:
        return selected | clicked
    return clicked


def mesh_can_delete(
        point_count: int,
        event: SelectionEventData,
        interactions: set[int]) -> bool:
    """True when the delete would leave at least three control points."""
    deleted = points_to_delete(event.existing_selections or (), interactions)
    return point_count - len(deleted) >= 3


def mesh_get_possible_actions(
        event: SelectionEventData,
        interactions: set[int],
        can_delete_fn: Callable[[SelectionEventData, set[int]], bool]) -> ControlPointActionResult:
    """Shared hover/preview action resolution for mesh and grid transforms."""
    middle_create = middle_click_create_action(event)
    if middle_create is not None:
        return middle_create

    actions = ControlPointAction.NONE
    if event.IsMouseInput | event.IsKeyboardInput:
        if len(interactions) == 0:
            if event.IsOnlyShiftPressed:
                actions = ControlPointAction.CREATE
            elif event.IsOnlyAltPressed and len(event.existing_selections or set()) == 1:
                actions = ControlPointAction.CALL_TO_MOUSE
            elif event.IsKeyChordPressed(InputModifiers.AltKey | InputModifiers.ShiftKey):
                actions = ControlPointAction.CREATE_REGISTER
            elif event.IsChordPressed(InputModifiers.ControlKey):
                if len(event.existing_selections or ()) <= 1:
                    actions |= ControlPointAction.TRANSLATE_ALL
            elif event.IsOnlyAltPressed:
                actions = ControlPointAction.LASSO_SELECT
            else:
                actions = ControlPointAction.BOX_SELECT
            return ControlPointActionResult(actions, interactions)

        if len(interactions) >= 1:
            if event.IsOnlyShiftPressed and can_delete_fn(event, interactions):
                actions |= ControlPointAction.DELETE
            elif event.IsLeftMousePressed:
                if event.IsKeyChordPressed(InputModifiers.ShiftKey | InputModifiers.AltKey):
                    actions |= ControlPointAction.REGISTER
                elif event.IsOnlyCtrlPressed:
                    if len(event.existing_selections or ()) <= 1:
                        actions |= ControlPointAction.TRANSLATE_ALL
                else:
                    actions |= ControlPointAction.TRANSLATE
            elif event.IsRightMousePressed:
                if event.IsOnlyShiftPressed and can_delete_fn(event, interactions):
                    actions |= ControlPointAction.DELETE
        return ControlPointActionResult(actions, interactions)

    return ControlPointActionResult(ControlPointAction.NONE, interactions)


def _empty_click_action(event: SelectionEventData) -> ControlPointAction:
    """Click-without-drag on empty space: clear, create, or call-to-mouse."""
    if event.IsOnlyAltPressed and event.existing_selections is not None and len(event.existing_selections) == 1:
        return ControlPointAction.CALL_TO_MOUSE
    if event.IsOnlyShiftPressed:
        return ControlPointAction.CREATE
    if event.IsKeyChordPressed(InputModifiers.AltKey | InputModifiers.ShiftKey):
        return ControlPointAction.CREATE_REGISTER
    if event.NoModifierKeys:
        return ControlPointAction.REPLACE_SELECTION
    return ControlPointAction.NONE


def _empty_drag_action(event: SelectionEventData) -> ControlPointAction:
    """Left-drag on empty space: box, lasso, or translate-all."""
    if event.IsChordPressed(InputModifiers.ControlKey | InputModifiers.LeftMouseButton):
        if len(event.existing_selections or ()) > 1:
            return ControlPointAction.NONE
        return ControlPointAction.TRANSLATE_ALL
    if not event.IsLeftMousePressed:
        return ControlPointAction.NONE
    if event.IsOnlyAltPressed or event.IsKeyChordPressed(InputModifiers.AltKey | InputModifiers.ShiftKey):
        return ControlPointAction.LASSO_SELECT
    if event.NoModifierKeys or event.IsOnlyShiftPressed:
        return ControlPointAction.BOX_SELECT
    return ControlPointAction.NONE


def mesh_get_action(
        event: SelectionEventData,
        interactions: set[int],
        can_delete_fn: Callable[[SelectionEventData, set[int]], bool]) -> ControlPointActionResult:
    """Shared press/drag/release action resolution for mesh and grid transforms."""
    delete_key = resolve_delete_key_action(event, interactions, can_delete_fn)
    if delete_key is not None:
        return delete_key

    if (event.IsKeyboardInput and event.input == InputEvent.Press and event.keycode == Qt.Key.Key_T
            and event.NoModifierKeys):
        return ControlPointActionResult(ControlPointAction.DRAW_TEAR, set())

    middle_create = middle_click_create_action(event)
    if middle_create is not None:
        return middle_create

    action = ControlPointAction.NONE
    if event.IsMouseInput or event.IsKeyboardInput:
        if event.input == InputEvent.Press:
            if len(interactions) == 0:
                # Empty-space press is delayed so click vs box/lasso can be disambiguated.
                action = ControlPointAction.NONE
            elif len(interactions) >= 1:
                if event.IsLeftMousePressed:
                    if event.IsKeyChordPressed(InputModifiers.ShiftKey | InputModifiers.AltKey):
                        action = ControlPointAction.REGISTER
                    elif event.IsOnlyShiftPressed:
                        action = ControlPointAction.TOGGLE_SELECTION
                    elif event.NoModifierKeys:
                        action = ControlPointAction.REPLACE_SELECTION
                elif event.IsRightMousePressed:
                    if event.IsOnlyShiftPressed and can_delete_fn(event, interactions):
                        action = ControlPointAction.DELETE

        elif event.input == InputEvent.Drag:
            if (event.IsChordPressed(InputModifiers.ControlKey | InputModifiers.LeftMouseButton)
                    and len(event.existing_selections or ()) <= 1):
                action = ControlPointAction.TRANSLATE_ALL
            elif len(interactions) == 0:
                action = _empty_drag_action(event)
            elif len(interactions) > 0:
                if event.IsLeftMousePressed and event.IsOnlyShiftPressed:
                    action = ControlPointAction.BOX_SELECT
                elif event.IsLeftMousePressed and event.NoModifierKeys:
                    action = ControlPointAction.TRANSLATE

        elif event.input == InputEvent.Release:
            if len(interactions) == 0 and event.IsLeftMouseChanged:
                action = _empty_click_action(event)

    return ControlPointActionResult(action, interactions)
