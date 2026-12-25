"""
Created on Feb 10, 2015

@author: u0490822
"""

from __future__ import annotations

from dependency_injector.wiring import Provide
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget
from PyQt6.QtGui import QGuiApplication, QMouseEvent, QKeyEvent, QWheelEvent
import nornir_imageregistration
from pyre.array_host import yx_host

import abc
import math
import time
import pyre
from pyre.selection_event_data import PointPair
import pyre.ui
from pyre.interfaces import StatusChangeCallback
from pyre.commands.transform_undo import save_points_undo, save_rigid_undo
from pyre.commands.uicommandbase import UICommandBase, InstantCommandBase
from pyre.interfaces.managers import ICommandHistory, ICommandQueue
from pyre.space import Space

from pyre.container import IContainer
from pyre.transform_edit_policy import (
    rigid_rotation_locked,
    wheel_rotate_locked,
)
from pyre.controllers.transform_display import gesture_for_wheel_rotate
from pyre.interfaces.viewtype import ViewType
from pyre.commands.extensions import wheel_scroll_steps
from pyre.views.composite_display import (
    lookat_delta_from_display_delta,
    world_point_pair_for_composite_mouse,
    apply_composite_display_pan_delta,
    resolve_composite_display_draw_params,
    target_space_lookat_for_stos_view,
    is_plausible_world_delta,
    is_plausible_world_point,
)
from pyre.views.gltiles import is_rigid_transform

import pyre.ui.widgets.imagetransformviewpanel as imagetransformviewpanel_module


def wheel_applies_warped_transform(controller: object) -> bool:
    """True when Ctrl+wheel may rotate the transform.

    Queued (busy) control points must stay put, so leftover modifiers after
    Shift+Space zoom the camera instead of rotating the registration.
    """
    busy = getattr(controller, "busy_point_ids", None)
    return not bool(busy)


def wheel_applies_relative_scale(controller: object) -> bool:
    """True when Shift+wheel (or Alt+Shift+wheel) may scale the transform.

    Whole-transform scale is only allowed with no UI selection and no queued
    (busy) points. Otherwise leftover Shift zooms the camera.
    """
    if not wheel_applies_warped_transform(controller):
        return False
    checker = getattr(controller, "has_ui_control_point_selection", None)
    if callable(checker):
        return not checker()
    return True


# Shift+wheel ≈ 2% per notch; Alt+Shift+wheel ≈ 0.5% (4x finer — visible but slow).
_WHEEL_SCALE_DIVISOR = 50.0
_WHEEL_SCALE_FINE_DIVISOR = 200.0

# A press that moves less than this (screen px) before release is a click, not a drag. Chosen by feel.
DRAG_THRESHOLD_PX = 5.0

# Wheel notches closer together than this are one scale or rotate gesture, undone by one Ctrl+Z.
# Chosen by feel: longer than the pause between finger strokes on the wheel.
WHEEL_GESTURE_GAP_S = 1.0


def wheel_keyboard_modifiers(event: QWheelEvent) -> Qt.KeyboardModifier:
    """Live keyboard modifiers for a wheel event (event bits can lag on Windows)."""
    return event.modifiers() | QGuiApplication.queryKeyboardModifiers()


def wheel_relative_scale_delta(scroll_y: float, *, fine: bool = False) -> float:
    """Multiplicative scale factor for one wheel step (1.0 = no change)."""
    divisor = _WHEEL_SCALE_FINE_DIVISOR if fine else _WHEEL_SCALE_DIVISOR
    return 1.0 + (-scroll_y / divisor)


def wheel_scale_uses_target_points(
        model: nornir_imageregistration.ITransform | None,
        view_type: ViewType | None,
        space: Space) -> bool:
    """True when Shift(+Alt)+scroll should scale TargetPoints (composite/target mesh-like).

    Rigid CS2D stays on ``ScaleWarpedAboutSourcePoint`` with a source-space pivot.
    """
    if model is None or is_rigid_transform(model):
        return False
    if not isinstance(model, nornir_imageregistration.ITransformRelativeScaling):
        return False
    return view_type == ViewType.Composite or space == Space.Target


class NavigationCommandBase(UICommandBase, abc.ABC):
    """
    A command that needs to handle the mouse position in volume coordinates
    """

    _last_mouse_position: tuple[float, float] | None
    _transform_controller: pyre.state.TransformController  # type: ignore[attr-defined]

    # Bounds the camera is allowed to travel within
    _bounds: nornir_imageregistration.Rectangle

    _history_manager: ICommandHistory = Provide[pyre.container.IContainer.history_manager]  # type: ignore[attr-defined]

    _commandqueue: ICommandQueue

    config = Provide[IContainer.config]

    # time.monotonic() of the last wheel notch that changed the transform, shared by every panel's command.
    _last_wheel_edit_s: float = -math.inf

    @property
    def history_manager(self) -> ICommandHistory:
        return self._history_manager

    @property
    def camera(self) -> pyre.ui.Camera:
        """The camera used by the command."""
        return self._camera

    @property
    def space(self) -> Space:
        """The space the command is operating in"""
        return self._space

    def __init__(self,
                 parent: QWidget,
                 transform_controller: pyre.viewmodels.TransformController,  # type: ignore[attr-defined]
                 camera: pyre.ui.Camera,
                 space: Space,
                 bounds: nornir_imageregistration.Rectangle,
                 commandqueue: ICommandQueue,
                 completed_func: StatusChangeCallback | None = None):
        """
        :param window parent: Window to subscribe to for events
        :param func completed_func: Function to call when command has completed
        :param Camera camera: Camera to use for mapping screen to volume coordinates
        :param commandqueue: Queue to add commands to if we need to start a new command
        """
        self._last_mouse_position = None
        self._space = space
        self._bounds = bounds
        self._transform_controller = transform_controller
        self._camera = camera
        self._commandqueue = commandqueue
        super(NavigationCommandBase, self).__init__(parent=parent,
                                                    completed_func=completed_func)

    def _stos_image_panel(self) -> imagetransformviewpanel_module.ImageTransformViewPanel | None:
        """Return the ImageTransformViewPanel hosting this command, if any (not mosaic)."""
        w = self.parent
        if w is None:
            return None
        cand = w.parent()
        if isinstance(cand, imagetransformviewpanel_module.ImageTransformViewPanel):
            return cand
        return None

    def _view_type(self) -> ViewType | None:
        """View type for the STOS panel hosting this command, if known."""
        panel = self._stos_image_panel()
        return panel.view_type if panel is not None else None

    @staticmethod
    def ParamToMousePosition(e: QMouseEvent | QWheelEvent | tuple[float, float]) -> tuple[float, float]:
        """
        :param e Either a QMouseEvent or a tuple of (y, x) coordinates:
        :return: (y, x) coordinates of mouse
        """

        if isinstance(e, tuple):
            y, x = e
        elif isinstance(e, QMouseEvent) or isinstance(e, QWheelEvent):
            x, y = e.position().x(), e.position().y()
        else:
            raise ValueError("Unknown e type")

        return y, x

    @staticmethod
    def GetCorrectedMousePosition(e: QMouseEvent | QWheelEvent | tuple[float, float], height: int) -> tuple[float, float]:
        """Qt mouse coordinates have origin at top-left, convert to bottom-left origin"""
        y, x = NavigationCommandBase.ParamToMousePosition(e)

        return height - y, x

    def get_space_position(self, e: QMouseEvent | QWheelEvent | tuple[float, float]) -> tuple[float, float]:
        """
        Return the mouse position in the source or target space, matching the source property of our instance
        :param e: QMouseEvent or (y,x) tuple
        :return: (y,x) tuple
        """
        y, x = NavigationCommandBase.ParamToMousePosition(e)
        cy, cx = self.GetCorrectedMousePosition((y, x), self.height)
        return self.camera.ImageCoordsForMouse(cy, cx)  # type: ignore[return-value]

    def _adjust_camera_lookat_for_cursor(self, before: PointPair, after: PointPair) -> None:
        """Keep the world point under the cursor when zooming or panning."""
        view = self._view_type()
        model = self._transform_controller.TransformModel
        if view == ViewType.Composite and model is not None:
            if is_rigid_transform(model):
                delta_display = after.target - before.target
                if not is_plausible_world_delta(
                        delta_display, self.camera,
                        transform_controller=self._transform_controller):
                    return
                delta_lookat = lookat_delta_from_display_delta(model, delta_display)
                if not is_plausible_world_delta(
                        delta_lookat, self.camera,
                        transform_controller=self._transform_controller):
                    return
                proposed = self.camera.lookat - delta_lookat
                if not is_plausible_world_point(
                        proposed, self.camera,
                        transform_controller=self._transform_controller):
                    return
                self.camera.lookat = proposed
                return
            delta_display = after.target - before.target
            if not is_plausible_world_delta(
                    delta_display, self.camera,
                    transform_controller=self._transform_controller):
                return
            apply_composite_display_pan_delta(
                self.camera, self._transform_controller, -delta_display)
            return
        delta = after[self.space] - before[self.space]
        if not is_plausible_world_delta(
                delta, self.camera,
                transform_controller=self._transform_controller):
            return
        proposed = self.camera.lookat - delta
        if not is_plausible_world_point(
                proposed, self.camera,
                transform_controller=self._transform_controller):
            return
        self.camera.lookat = proposed

    def _translate_camera_by_display_delta(self, display_delta: tuple[float, float]) -> None:
        """Pan the camera; on composite, delta is in target display space."""
        view = self._view_type()
        model = self._transform_controller.TransformModel
        if view == ViewType.Composite and model is not None:
            apply_composite_display_pan_delta(
                self.camera, self._transform_controller, np.asarray(display_delta, dtype=np.float64))
            return
        self._camera.translate(display_delta)

    def get_world_positions(self, e: QMouseEvent | QWheelEvent | tuple[float, float]) -> PointPair:
        """
        Returns a tuple of the mouse position in both source and target space.
        When no transform is loaded (TransformModel is None) both spaces return the
        camera-space position so that panning and cursor tracking remain functional.
        :param e:
        :return:
        """
        y, x = NavigationCommandBase.ParamToMousePosition(e)
        cy, cx = self.GetCorrectedMousePosition((y, x), self.height)

        if self._view_type() == ViewType.Composite:
            composite_pair = world_point_pair_for_composite_mouse(
                self.camera, self._transform_controller, cy, cx)
            if composite_pair is not None:
                return composite_pair

        position = np.array(self.camera.ImageCoordsForMouse(cy, cx))

        if self._transform_controller.TransformModel is None:
            host_position = yx_host(position)
            return PointPair(target=host_position, source=host_position)

        if self._space == Space.Source:
            host_source = yx_host(position)
            mapped = yx_host(self._transform_controller.Transform(position, extrapolate=True))
            if not np.all(np.isfinite(mapped)):
                mapped = host_source
            return PointPair(target=mapped,
                             source=host_source)
        elif self._space == Space.Target:
            mapped = yx_host(self._transform_controller.InverseTransform(position, extrapolate=True))
            host_target = yx_host(position)
            if not np.all(np.isfinite(mapped)):
                # Outside hull / cold RBF: keep status usable without poisoning history.
                mapped = host_target
            return PointPair(target=host_target,
                             source=mapped)
        else:
            raise ValueError("Unknown space")

    def _save_wheel_undo(self) -> None:
        """Save the transform for Ctrl+Z before the first notch of a wheel scale or rotate gesture."""
        now = time.monotonic()
        starts_gesture = now - NavigationCommandBase._last_wheel_edit_s > WHEEL_GESTURE_GAP_S
        NavigationCommandBase._last_wheel_edit_s = now
        if not starts_gesture:
            return
        controller = self._transform_controller
        if is_rigid_transform(controller.TransformModel):
            save_rigid_undo(self.history_manager, controller, controller.TransformModel.GetRigidState())
        else:
            save_points_undo(self.history_manager, controller.SetPoints, controller.points)

    def _keyboard_pan_delta(self, dy_frac: float, dx_frac: float) -> tuple[float, float]:
        """Return a display- or source-space pan step for WASD keyboard navigation."""
        view = self._view_type()
        model = self._transform_controller.TransformModel
        if view == ViewType.Composite and model is not None:
            _, bounds = resolve_composite_display_draw_params(
                self.camera,
                self._transform_controller,
                (self.height, self.parent.size().width()),
            )
            vis_h, vis_w = bounds.Height, bounds.Width
        else:
            vis_h = self.camera.visible_world_height
            vis_w = self.camera.visible_world_width
        return dy_frac * vis_h, dx_frac * vis_w

    def on_mouse_motion(self, event: QMouseEvent):
        """Called when the mouse moves"""

        try:
            width, height = self.parent.size().width(), self.parent.size().height()
            if width > 0 and height > 0:
                self.camera.window_size = np.array((height, width))
            (y, x) = self.GetCorrectedMousePosition(event, height)

            if self._last_mouse_position is None:
                self._last_mouse_position = (y, x)
                return

            # Only pan after a right-press established the drag; ignore buttoned moves that arrive first.
            if not (event.buttons() & Qt.MouseButton.RightButton):
                self._last_mouse_position = (y, x)
                return

            dx = x - self._last_mouse_position[nornir_imageregistration.iPoint.X]
            dy = (y - self._last_mouse_position[nornir_imageregistration.iPoint.Y])

            self._last_mouse_position = (y, x)

            if (self._view_type() == ViewType.Composite
                    and self._transform_controller.TransformModel is not None):
                scale = self.camera.scale
                if scale != 0.0:
                    display_delta = np.array((-dy / scale, -dx / scale), dtype=np.float64)
                    if np.all(np.isfinite(display_delta)):
                        apply_composite_display_pan_delta(
                            self.camera, self._transform_controller, display_delta)
            else:
                self.camera.pan_by_screen_delta(dx, dy, width, height)

            # Commenting this block until I have a command to translate control points
            # if event.buttons() & Qt.MouseButton.LeftButton:
            #     if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            #         # Translate all points
            #         self._transform_controller.TranslateFixed((ImageDY, ImageDX))
            #     else:
            #         # Create a point or drag a point
            #         if self.SelectedPointIndex is not None:
            #             self.SelectedPointIndex = self._transform_controller.MovePoint(self.SelectedPointIndex, ImageDX,
            #                                                                            ImageDY, space=self.space)
            #         elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:  # The shift key is selected and we do not have a last point dragged
            #             return
            #         else:
            #             # find nearest point
            #             self.SelectedPointIndex = self._transform_controller.TryDrag(ImageX, ImageY, ImageDX, ImageDY,
            #                                                                          self.SelectionMaxDistance,
            #                                                                          space=self.space)

        finally:
            event.accept()

    def on_mouse_scroll(self, e: QWheelEvent):
        try:
            if self.camera is None:
                return

            scroll_y = wheel_scroll_steps(e)

            # Keep camera pixel geometry aligned with the GL panel for zoom/rotate-to-cursor.
            panel_w, panel_h = self.parent.size().width(), self.parent.size().height()
            if panel_w > 0 and panel_h > 0:
                self._width, self._height = panel_w, panel_h
                self.camera.window_size = np.array((panel_h, panel_w))

            # Wheel events can keep Shift/Ctrl/Alt from an earlier gesture; merge event + live keys.
            wheel_mods = wheel_keyboard_modifiers(e)
            can_relative_scale = (
                not (wheel_mods & Qt.KeyboardModifier.ControlModifier)
                and isinstance(
                    self._transform_controller.TransformModel,
                    nornir_imageregistration.ITransformRelativeScaling)
                and wheel_applies_relative_scale(self._transform_controller)
            )
            # Shift+wheel = normal scale; Alt+Shift+wheel = fine scale (mirrors Ctrl+Shift rotate).
            shift_held = bool(wheel_mods & Qt.KeyboardModifier.ShiftModifier)
            alt_held = bool(wheel_mods & Qt.KeyboardModifier.AltModifier)
            want_scale = bool(can_relative_scale and shift_held)
            fine_scale = bool(want_scale and alt_held)
            if want_scale and scroll_y != 0.0:
                scale_delta = wheel_relative_scale_delta(scroll_y, fine=fine_scale)
                try:
                    point_pair = self.get_world_positions(e)
                    view = self._view_type()
                    model = self._transform_controller.TransformModel

                    self._save_wheel_undo()
                    self._transform_controller.begin_interactive_edit(
                        self.space,
                        view_type=self._view_type(),
                        gesture=gesture_for_wheel_rotate(
                            self.space, self._view_type(), self._transform_controller.type))
                    try:
                        if wheel_scale_uses_target_points(model, view, self.space):
                            # Composite glyphs live at TargetPoints; scale about the
                            # display/target cursor so the overlay grows under the mouse.
                            target_pivot = yx_host(point_pair.target).astype(np.float32)
                            self._transform_controller.ScaleFixed(
                                scale_delta, target_pivot, space=Space.Target)
                        else:
                            # ScaleWarpedAboutSourcePoint expects source-space pivot
                            # (same as rigid rotate).
                            source_pivot = yx_host(point_pair.source).astype(np.float32)
                            self._transform_controller.ScaleWarped(
                                scale_delta, source_pivot, space=self.space)
                        if view == ViewType.Composite:
                            pair_after = self.get_world_positions(e)
                            self._adjust_camera_lookat_for_cursor(point_pair, pair_after)
                    finally:
                        self._transform_controller.end_interactive_edit()
                    # GL panel + siblings that listen to transform-change all need a repaint.
                    self.parent.update()
                    win = self.parent.window()
                    if win is not None:
                        win.update()
                except NotImplementedError:
                    pass
            elif (
                    (wheel_mods & Qt.KeyboardModifier.ControlModifier)
                    and wheel_applies_warped_transform(self._transform_controller)
            ):  # rotate
                if wheel_rotate_locked(
                        self._transform_controller.type, self.space, self._view_type()):
                    pass
                else:
                    angle = float(abs(scroll_y) * 2) ** 2.0
                    if wheel_mods & Qt.KeyboardModifier.ShiftModifier:
                        angle = float(abs(scroll_y) / 2) ** 2.0

                    rangle = (angle / 180.0) * math.pi
                    if scroll_y < 0:
                        rangle = -rangle

                    # print "Angle: " + str(angle)
                    try:
                        point_pair = self.get_world_positions(e)
                        view = self._view_type()
                        if view == ViewType.Composite:
                            world_center = yx_host(point_pair.source).astype(np.float32)
                        elif self.space == Space.Source:
                            world_center = yx_host(point_pair.source).astype(np.float32)
                        else:
                            world_center = yx_host(point_pair.target).astype(np.float32)

                        self._save_wheel_undo()
                        self._transform_controller.begin_interactive_edit(
                            self.space,
                            view_type=self._view_type(),
                            gesture=gesture_for_wheel_rotate(
                                self.space, self._view_type(), self._transform_controller.type))
                        try:
                            self._transform_controller.Rotate(rangle, world_center, space=self.space)
                            if view == ViewType.Composite:
                                pair_after = self.get_world_positions(e)
                                self._adjust_camera_lookat_for_cursor(point_pair, pair_after)
                        finally:
                            self._transform_controller.end_interactive_edit()
                        self.parent.update()
                    except NotImplementedError:
                        pass

                # if isinstance(self._transform_controller.TransformModel, nornir_imageregistration.ITransformTargetRotation):
                #     self._transform_controller.TransformModel.RotateTargetPoints(-rangle,
                #                                       (state.currentStosConfig.FixedImageMaskViewModel.RawImageSize[0] / 2.0,
                #                                        state.currentStosConfig.FixedImageMaskViewModel.RawImageSize[1] / 2.0))
                # elif isinstance(self._transform_controller.TransformModel, nornir_imageregistration.ITransformSourceRotation):
                #     self._transform_controller.TransformModel.RotateSourcePoints(rangle,
                #                                           (state.currentStosConfig.WarpedImageViewModel.RawImageSize[
                #                                                0] / 2.0,
                #                                            state.currentStosConfig.WarpedImageViewModel.RawImageSize[
                #                                                1] / 2.0))

            else:
                zdelta = (1 + (scroll_y / 40))

                mouse_position = self.get_world_positions(e)

                new_scale = self.camera.scale * zdelta
                max_image_dimension_value = max(self._bounds.Width, self._bounds.Height)
                if self._transform_controller.width is not None:
                    max_transform_dimension = max(self._transform_controller.width, self._transform_controller.height)  # type: ignore[arg-type]
                    max_image_dimension_value = max(max_image_dimension_value, max_transform_dimension)

                if new_scale > max_image_dimension_value * 2.0:
                    new_scale = max_image_dimension_value * 2.0

                with self.camera.defer_change_events():
                    self.camera.scale = new_scale
                    # Cursor-lock uses before/after world positions. When the camera
                    # is already lost (runaway lookat from a bad transform), recenter
                    # instead of amplifying garbage coordinates.
                    if is_plausible_world_point(
                            self.camera.lookat, self.camera,
                            transform_controller=self._transform_controller):
                        mouse_position_after_scale = self.get_world_positions(e)
                        self._adjust_camera_lookat_for_cursor(
                            mouse_position, mouse_position_after_scale)
                    else:
                        panel = self._stos_image_panel()
                        if panel is not None:
                            panel.center_camera()
                        else:
                            self.camera.lookat = (0.0, 0.0)

                mouse_y, mouse_x = self.GetCorrectedMousePosition(e, self.height)
                self.parent.update()
                self._last_mouse_position = mouse_y, mouse_x
        finally:
            e.accept()

    @property
    def display_space(self) -> Space:
        """Space whose control points this panel draws; the Composite panel reports Source but draws in Target."""
        return Space.Target if self._view_type() == ViewType.Composite else self.space

    def _match_views_target_point(self) -> nornir_imageregistration.PointLike:
        """Return the Target-space point the 'M' key centres every view on: this view's centre."""
        return target_space_lookat_for_stos_view(
            self.camera,
            self._transform_controller,
            self.space,
            self._view_type(),
        )

    def on_key_down(self, e: QKeyEvent):
        keycode = e.key()

        symbol = ''
        try:
            # Convert key code to character if it's a printable ASCII character
            if 32 <= keycode <= 126:  # ASCII printable characters
                key_char = chr(keycode)
                symbol = key_char.lower()
        except:
            pass

        panel = self._stos_image_panel()
        if symbol == 'l' and panel is not None:
            panel.show_lines = not panel.show_lines
            self.parent.update()
            e.accept()
            return

        if symbol == 'a':  # "A" Character
            dy, dx = self._keyboard_pan_delta(0.0, -0.05)
            self._translate_camera_by_display_delta((dy, dx))
        elif symbol == 'd':  # "D" Character
            dy, dx = self._keyboard_pan_delta(0.0, 0.05)
            self._translate_camera_by_display_delta((dy, dx))
        elif symbol == 'w':  # "W" Character
            dy, dx = self._keyboard_pan_delta(0.05, 0.0)
            self._translate_camera_by_display_delta((dy, dx))
        elif symbol == 's':  # "S" Character
            dy, dx = self._keyboard_pan_delta(-0.05, 0.0)
            self._translate_camera_by_display_delta((dy, dx))

        elif keycode == Qt.Key.Key_PageUp:
            self.camera.scale *= 0.9
        elif keycode == Qt.Key.Key_PageDown:
            self.camera.scale *= 1.1
        # elif keycode == Qt.Key.Key_F1:
        #    self._image_transform_view.Debug = not self._image_transform_view.Debug
        elif symbol == 'm':
            # Match Source / Target / Composite to one point at this window's scale.
            # Canonical sync space is Target (control); each panel converts for its camera.
            look_at = self._match_views_target_point()
            config = pyre.state.get_current_stos_config()
            if config is not None:
                config.WindowsLookAtFixedPoint(look_at, self.camera.scale)

        elif symbol == 'z' and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            # A Spacebar batch saves its undo entry when its queue ends; cancelling ends it now, so this
            # Ctrl+Z undoes the batch and no queued alignment moves points after the undo.
            self._transform_controller.cancel_point_registrations()
            self.history_manager.Undo()
        elif symbol in ('x', 'y') and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.history_manager.Redo()
        elif symbol == 'f':
            self._transform_controller.FlipWarped()
            self.history_manager.SaveState(self._transform_controller.FlipWarped)

        e.accept()

    def on_key_up(self, e: QKeyEvent) -> None:
        e.accept()
