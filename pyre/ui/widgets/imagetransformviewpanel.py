"""
Created on Oct 16, 2012

@author: u0490822
"""
from __future__ import annotations
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING
import warnings

import PyQt6.QtGui
import numpy as np
from numpy.typing import NDArray

import OpenGL.GL as gl
from PyQt6.QtWidgets import QWidget, QLabel
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QWheelEvent, QMouseEvent, QResizeEvent

from dependency_injector.wiring import Provide
from dependency_injector.providers import Factory, Dict
import nornir_imageregistration
from nornir_imageregistration import ITransform
from pyre.interfaces import ICommand
from pyre.interfaces import ControlPointAction

from pyre.observable import ObservableSet
from pyre.interfaces.action import Action
from pyre.interfaces.managers import ICommandQueue, IGLContextManager
from pyre.interfaces.managers.image_viewmodel_manager import IImageViewModelManager
from pyre.interfaces.managers.transform_controller_glbuffer_manager import ITransformControllerGLBufferManager, \
    BufferType
import pyre.interfaces.managers.gl_context_manager
from pyre.mesh_display import TEAR_LINE_RGB
from pyre.settings import AppSettings
from pyre.space import Space
from pyre.state.managers.command_queue import CommandQueue

from pyre.ui.escape_claim import EscapeClaimFilter
from pyre.ui.widgets import imagetransformpanelbase
from pyre.controllers.transformcontroller import TransformController
from pyre.gl_engine import FrameBuffer
from pyre.gl_engine.framebuffer import blit_framebuffer_color
from pyre.views import (ClearDrawTextureState, CompositeTransformView, PointView, ImageTransformView,
                        SetDrawTextureState)
from pyre.views.interfaces import IImageTransformView
from pyre.container import IContainer
from nornir_imageregistration.transforms.transform_type import TransformType
from pyre.interfaces.viewtype import ViewType
from pyre.views.transformcontrollerview import (
    BinarySelectionMapper,
    TransformControllerView,
    selected_blink_phase,
)
from pyre.viewmodels.controlpointmap import ControlPointMap
from pyre.transform_edit_policy import source_panel_hint_message, rigid_rotation_locked
from pyre.views.composite_display import (
    camera_lookat_from_target_space,
    composite_control_point_draw_rows,
    composite_legend_rich_text,
    display_lookat_for_composite,
    rebase_composite_camera_to_display,
    resolve_composite_display_draw_params,
)
from pyre.views.registration_roi_overlay import (
    RegistrationRoiFadeTracker,
    draw_registration_roi_overlays,
    phase_correlation_roi_overlays,
    should_draw_registration_roi,
)


GLYPH_TIMER_IDLE_MS = 100
# While a registration is in flight: 5 Hz. Selected blink is wall-clock 2 Hz;
# the busy comet is 1 rev/s (5 samples/rev). 33 ms was smoother spin, not blink.
GLYPH_TIMER_REGISTRATION_MS = 200


if TYPE_CHECKING:
    from pyre.commands.stos.drawtearcommand import TearPreview

# Overlay lines on top of the image, chosen by eye.
HIGHLIGHT_START_RGB = (40, 90, 255)
HIGHLIGHT_END_RGB = (255, 30, 30)
OVERLAY_LINE_WIDTH_PX = 2
TEAR_VERTEX_RADIUS_PX = 3
HIGHLIGHT_LINE_WIDTH_PX = 5


def glyph_timer_interval_ms(*, point_queue_busy: bool, job_busy: bool) -> int:
    """Return the glyph-paint interval; slower while any registration is running."""
    if point_queue_busy or job_busy:
        return GLYPH_TIMER_REGISTRATION_MS
    return GLYPH_TIMER_IDLE_MS


def glyph_timer_needs_paint(*, has_selection: bool, blink_phase_changed: bool,
                            point_queue_busy: bool, job_busy: bool) -> bool:
    """True when a glyph-timer tick would change what the panel shows.

    The busy comet and running jobs animate on every tick. A selection only needs a
    paint when its blink phase has flipped since the last one. Anything else that
    changes the picture requests its own repaint.
    """
    if point_queue_busy or job_busy:
        return True
    return has_selection and blink_phase_changed


@dataclass
class ImageTransformPanelConfig:
    glcontext_manager: pyre.interfaces.managers.gl_context_manager.IGLContextManager
    transform_controller: TransformController
    transformglbuffer_manager: ITransformControllerGLBufferManager
    imageviewmodel_manager: IImageViewModelManager
    view_type: ViewType  # Type of view to display
    imagename_space_mapping: dict[str, Space]  # Maps an image name to a space


class ImageTransformViewPanel(imagetransformpanelbase.ImageTransformPanelBase):
    """
    The main editing control for a transform.
    """
    _settings: AppSettings = Provide[IContainer.settings]

    _CurrentDragPoint: int | None = None
    _HighlightedPointIndex: int | None = 0
    _space: pyre.Space
    _image_transform_view: IImageTransformView | None = None  # The transformed image
    _show_lines: bool = False
    _image_layer_dirty: bool = True
    _retained_image_buffer: FrameBuffer | None = None
    _config: ImageTransformPanelConfig

    _command: ICommand | None
    _command_queue: CommandQueue
    _transform_controller: TransformController

    _imageviewmodel_manager: IImageViewModelManager = Provide[IContainer.image_viewmodel_manager]
    _glcontext_manager: IGLContextManager = Provide[IContainer.glcontext_manager]
    _transformglbuffer_manager: ITransformControllerGLBufferManager = Provide[IContainer.transform_gl_buffer_manager]

    _view_type: ViewType
    _transform_type_to_command_action_map: dict[TransformType, dict[ControlPointAction, Factory]] = Provide[  # type: ignore[assignment]
        IContainer.action_command_map]

    _imagename_space_mapping: dict[str, Space]  # Maps an image name to a space

    _transform_controller_view: TransformControllerView | None

    _fixed_layer_hint: QLabel | None = None
    _composite_legend: QLabel | None = None

    _selected_points: ObservableSet[int]  # The indices of the selected points
    _painted_blink_phase: int | None = None  # Selected-glyph blink phase in the last paint
    _registration_roi_fade: RegistrationRoiFadeTracker
    _escape_claim_filter: EscapeClaimFilter

    @property
    def control_point_scale(self) -> float:
        """Determines how large control points are rendered"""
        return self._settings.ui.control_point_search_radius

    @property
    def imagename_space_mapping(self) -> dict[str, Space]:
        """Maps an image name to a space"""
        return self._imagename_space_mapping

    @property
    def view_type(self) -> ViewType:
        return self._view_type

    @property
    def show_lines(self) -> bool:
        return self._show_lines

    @show_lines.setter
    def show_lines(self, value: bool):
        if self._show_lines == value:
            return
        self._show_lines = value
        self.mark_image_layer_dirty()

    @property
    def space(self) -> pyre.Space:
        """Which space the image is rendered in, Target or Source space"""
        return self._space

    @property
    def FixedSpace(self) -> bool:
        warnings.warn("FixedSpace is deprecated.  Use space instead")
        return self._space == pyre.Space.Source

    @property
    def SelectedPointIndex(self) -> int | None:
        return ImageTransformViewPanel._CurrentDragPoint

    @SelectedPointIndex.setter
    def SelectedPointIndex(self, value: int | None):
        ImageTransformViewPanel._CurrentDragPoint = value

        if value is not None:
            ImageTransformViewPanel._HighlightedPointIndex = value

        print(
            f'Set Selected Point Index {value} cdp: {ImageTransformViewPanel._CurrentDragPoint} hpi: {ImageTransformViewPanel._HighlightedPointIndex}')

    @property
    def transform(self) -> nornir_imageregistration.ITransform:
        return self._transform_controller.TransformModel

    @property
    def transform_controller(self) -> TransformController:
        return self._transform_controller

    @property
    def image_transform_view(self) -> IImageTransformView | None:
        return self._image_transform_view

    @image_transform_view.setter
    def image_transform_view(self, value: IImageTransformView):
        self._image_transform_view = value

    @property
    def max_image_dimension(self):
        assert self.image_transform_view is not None
        return max([self.image_transform_view.width, self.image_transform_view.height])  # type: ignore[arg-type]

    def __init__(self,
                 parent: QWidget,
                 space: Space,
                 view_type: ViewType,
                 transform_controller: TransformController,
                 imagename_space_mapping: dict[str, Space],
                 selected_points: ObservableSet[int],
                 **kwargs):
        """
        Constructor
        :param space:
        """
        self._selected_points = selected_points
        self._registration_roi_fade = RegistrationRoiFadeTracker()
        self._command = None  # type: ignore[assignment]
        self._transform_controller_view = None  # type: ignore[assignment]
        self._imagename_space_mapping = imagename_space_mapping
        self._view_type = view_type
        self._transform_controller = transform_controller
        self._space = space
        self._command_queue = CommandQueue()  # type: ignore[assignment]

        super().__init__(parent=parent,
                         transform_controller=transform_controller,
                         **kwargs)

        # Commands that use Escape themselves keep it from the window's
        # "Cancel registration" shortcut while they are active.
        self._escape_claim_filter = EscapeClaimFilter(lambda: self._command, self)
        self._glpanel.installEventFilter(self._escape_claim_filter)
        self.installEventFilter(self._escape_claim_filter)

        # Create a timer for periodic updates
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_timer)

        self.ShowWarped = False
        self.glFunc = gl.GL_FUNC_ADD
        self.LastDrawnBoundingBox = None

        self._image_transform_view = None
        self._image_layer_dirty = True
        self._retained_image_buffer = None

        self.DebugTickCounter = 0
        # Use singleShot timer that reschedules itself instead of repeating timer
        # This works around a Qt issue where repeating timers stop firing
        QTimer.singleShot(GLYPH_TIMER_IDLE_MS, self.on_timer_singleshot)

        self.statusbar.space = self.space

        self._glpanel._overlay_paint_method = self._paint_overlay
        self._glpanel._overlay_paint_enabled = self._has_overlay
        transform_controller.mesh_display.add_repaint_listener(self._glpanel.update)

        self._imageviewmodel_manager.add_change_event_listener(self.on_imageviewmodelmanager_change)

        # Subscribe directly to context activation events
        self.subscribe_context_activation(self._glcontext_manager)

        transform_controller.AddOnModelReplacedEventListener(self._on_transform_model_changed)
        transform_controller.AddOnChangeEventListener(self._on_transform_controller_changed)
        transform_controller.AddOnBusyPointsChanged(self._on_busy_points_changed)

        if self._view_type == ViewType.Source and self._space == Space.Source:
            self._fixed_layer_hint = QLabel(self)
            self._fixed_layer_hint.setStyleSheet(
                "QLabel { background-color: rgba(255, 255, 255, 210); color: black; padding: 4px 8px; }")
            self._fixed_layer_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self._fixed_layer_hint.hide()
            self._update_layer_policy_hints()
        elif self._view_type == ViewType.Target and self._space == Space.Target:
            self._warped_layer_hint = QLabel(self)
            self._warped_layer_hint.setText(
                "Rigid transform — translate here; rotate in Composite view (Ctrl+scroll)")
            self._warped_layer_hint.setStyleSheet(
                "QLabel { background-color: rgba(255, 255, 255, 210); color: black; padding: 4px 8px; }")
            self._warped_layer_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self._warped_layer_hint.hide()
            self._update_layer_policy_hints()
        elif self._view_type == ViewType.Composite:
            self._composite_legend = QLabel(self)
            self._composite_legend.setTextFormat(Qt.TextFormat.RichText)
            self._composite_legend.setText(composite_legend_rich_text())
            self._composite_legend.setStyleSheet(
                "QLabel { background-color: rgba(0, 0, 0, 160); padding: 4px 8px; }")
            self._composite_legend.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self._composite_legend.adjustSize()
            self._position_composite_legend()
            self._composite_legend.show()
            self._composite_legend.raise_()

    def _update_layer_policy_hints(self) -> None:
        """Show corner hints when transform-edit policy blocks actions in this panel."""
        if getattr(self, '_fixed_layer_hint', None) is not None:
            msg = source_panel_hint_message(
                self._transform_controller.TransformModel,
                self._transform_controller.type,
                self._space,
                self._view_type)
            if msg is not None:
                self._fixed_layer_hint.setText(msg)
                self._fixed_layer_hint.adjustSize()
                self._fixed_layer_hint.move(8, 8)
                self._fixed_layer_hint.show()
                self._fixed_layer_hint.raise_()
            else:
                self._fixed_layer_hint.hide()
        if getattr(self, '_warped_layer_hint', None) is not None:
            if rigid_rotation_locked(self._transform_controller.type, self._view_type):
                self._warped_layer_hint.adjustSize()
                self._warped_layer_hint.move(8, 8)
                self._warped_layer_hint.show()
                self._warped_layer_hint.raise_()
            else:
                self._warped_layer_hint.hide()

    def _update_fixed_layer_hint(self) -> None:
        """Backward-compatible alias for layer policy hint refresh."""
        self._update_layer_policy_hints()

    def _position_composite_legend(self) -> None:
        """Anchor the composite source/target legend in the top-right corner."""
        if self._composite_legend is None:
            return
        self._composite_legend.adjustSize()
        margin = 8
        self._composite_legend.move(
            max(margin, self.width() - self._composite_legend.width() - margin),
            margin,
        )

    def on_resize(self, event: QResizeEvent) -> None:
        """Handle resize and keep overlay hints anchored."""
        super().on_resize(event)
        if getattr(self, '_fixed_layer_hint', None) is not None and self._fixed_layer_hint.isVisible():
            self._fixed_layer_hint.move(8, 8)
        if getattr(self, '_warped_layer_hint', None) is not None and self._warped_layer_hint.isVisible():
            self._warped_layer_hint.move(8, 8)
        self._position_composite_legend()

    def __del__(self):
        try:
            self._imageviewmodel_manager.remove_change_event_listener(self.on_imageviewmodelmanager_change)
        except ValueError:
            pass

        try:
            self._transform_controller.RemoveOnModelReplacedEventListener(self._on_transform_model_changed)
        except ValueError:
            pass

        try:
            self._transform_controller.RemoveOnChangeEventListener(self._on_transform_controller_changed)
        except ValueError:
            pass

        try:
            self._transform_controller.RemoveOnBusyPointsChanged(self._on_busy_points_changed)
        except ValueError:
            pass

    def _composite_deferred_redraw(self) -> None:
        """Refill composite overlay FBOs after sub-view GL objects catch up."""
        self.mark_image_layer_dirty()
        self._glpanel.update()

    def mark_image_layer_dirty(self) -> None:
        """Request a full texture-layer redraw on the next paint."""
        self._image_layer_dirty = True

    def _ensure_retained_image_buffer(self) -> FrameBuffer:
        """Return the Source/Target panel background FBO, creating it on first use."""
        if self._retained_image_buffer is None:
            self._retained_image_buffer = FrameBuffer(self._glpanel.gl_funcs)
        return self._retained_image_buffer

    def _draw_retained_image_layer(
            self,
            view_proj: np.ndarray,
            draw_kwargs: dict[str, object],
            default_fbo: int,
            ov_w: int,
            ov_h: int,
            refill: bool) -> None:
        """Draw or blit the retained Source/Target image background."""
        if self._image_transform_view is None:
            return
        fbo_size = (ov_h, ov_w)
        buffer = self._ensure_retained_image_buffer()
        layer_fbo = buffer.get_or_create_fbo(fbo_size)
        if refill or not buffer.color_valid:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, int(layer_fbo))
            gl.glViewport(0, 0, ov_w, ov_h)
            gl.glClearColor(0, 0.1, 0, 1)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT)
            self._image_transform_view.draw(view_proj, **draw_kwargs)
            buffer.mark_color_valid()
        blit_framebuffer_color(int(layer_fbo), int(default_fbo), ov_w, ov_h)
        gl.glViewport(0, 0, ov_w, ov_h)

    def _image_layer_dirty_for_transform(self, _controller: TransformController) -> bool:
        """True when a transform change alters visible image pixels in this panel."""
        if self.view_type == ViewType.Composite:
            return True
        return self.show_lines

    def _on_transform_controller_changed(self, controller: TransformController) -> None:
        """Repaint when registration or display overlays change in another STOS view."""
        if self._view_type == ViewType.Composite:
            pending = controller.consume_pending_composite_display_preserve()
            if pending is not None:
                rebase_composite_camera_to_display(self.camera, controller, pending)
        if self._image_layer_dirty_for_transform(controller):
            self.mark_image_layer_dirty()
        self._glpanel.update()

    def _on_transform_model_changed(self,
                                    controller: TransformController,
                                    old: ITransform | None,
                                    new: ITransform):
        """Called when the model in the transform controller changes.  This is not called when the
        transform is modified, only when the model is replaced"""
        self._update_fixed_layer_hint()
        # Force tile/control-point redraw even if a coalesced OnChange was dropped.
        image_view = self._image_transform_view
        if image_view is not None:
            on_changed = getattr(image_view, "OnTransformChanged", None)
            if callable(on_changed):
                on_changed(controller)
        if self._transform_controller_view is not None:
            self._transform_controller_view._sync_control_points_from_controller()
        self.mark_image_layer_dirty()
        self._glpanel.update()

        # Replace the active command so type-specific action maps (rigid Space
        # refine vs mesh/RBF register) match the new model. A Completed command
        # has no events bound; activate a fresh default instead of returning.
        if self._command is None or self._command.status == pyre.CommandStatus.Completed:
            self.activate_command()
            return

        if old is not new or (old is not None and new is not None and old.type != new.type):
            self._command.cancel()

    def subscribe_context_activation(self, glcontext_manager: IGLContextManager):
        glcontext_manager.add_glcontext_added_event_listener(self.create_objects)

    def activate_command(self, previous_command: ICommand | None = None) -> None:
        """Activate the next queued command, or a default one, as this panel's only event handler.

        ``previous_command`` is set when called back by a finished command. If that command is no
        longer the active one, a model change already replaced it, so the callback is stale: a
        second command would chain onto the first's mouse handlers and both would pan
        (James, 2026-11-19: Source/Target panned at twice the cursor speed).
        """
        if previous_command is not None and previous_command is not self._command:
            return
        command_factory = self._transform_type_to_command_action_map[self.transform_controller.type]  # type: ignore[index]
        self._command = self._command_queue.get()
        if self._command is None:
            # Use GL panel as parent so mouse events and resize use GL viewport coordinates
            gl_w, gl_h = self._glpanel.width(), self._glpanel.height()
            bounds = nornir_imageregistration.Rectangle.CreateFromPointAndArea((0, 0), (gl_w, gl_h))
            self._command = command_factory[ControlPointAction.NONE](parent=self._glpanel,  # type: ignore[index]
                                                                     completed_func=None,
                                                                     commandqueue=self._command_queue,
                                                                     camera=self.camera,
                                                                     bounds=bounds,
                                                                     space=self.space,
                                                                     selected_points=self._selected_points)

        # Ensure we load the next command when this command finishes
        assert self._command is not None
        self._command.add_completed_callback(self.activate_command)
        # Do not print here (e.g. "Activating command: ...") - reduces console noise
        self._command.activate()
        self._update_fixed_layer_hint()

    def on_imageviewmodelmanager_change(self,
                                        name: str,
                                        action: Action,
                                        image: pyre.viewmodels.ImageViewModel):
        """Called when an imageviewmodel is added or removed from the manager"""
        print(
            f'* ImageTransformViewPanel.on_imageviewmodelmanager_change {name} {action.value} self: {self.imagename_space_mapping}')
        if name not in self.imagename_space_mapping:
            print('\tDoes not match')
            return  # Not of interest to our class

        if action == Action.ADD:
            self._handle_add_imageviewmodel_event(name, image)
        elif action == Action.REMOVE:
            self._handle_remove_imageviewmodel_event(name)
        else:
            raise NotImplementedError()

    def _handle_add_imageviewmodel_event(self, name: str, image: pyre.viewmodels.ImageViewModel):
        """Process an add event from the imageviewmodel manager"""
        if self.view_type == ViewType.Composite:
            if self._image_transform_view is None:
                print('\tAdding CompositeTransformView')
                self._image_transform_view = CompositeTransformView(display_space=Space.Target,
                                                                    activate_context=self.glcanvas.activate_context,
                                                                    source_image_name=ViewType.Source.value,
                                                                    target_image_name=ViewType.Target.value,
                                                                    transform_controller=self.transform_controller,
                                                                    gl_funcs=self._glpanel._gl_funcs)  # type: ignore[arg-type]
                self._wire_tile_mesh_repaint(self._image_transform_view)
                # First paintGL can run before sub-view GL meshes exist; dirty so
                # deferred updates refill both overlay FBOs instead of reusing empty ones.
                QTimer.singleShot(50, self._composite_deferred_redraw)
                QTimer.singleShot(150, self._composite_deferred_redraw)
            else:
                # Second add (Target) - drop the source-only retained overlay and redraw.
                self.mark_image_layer_dirty()
                self._glpanel.update()
        else:
            print(f'\tAdding ImageTransformView {name} in space {self.space.value}')
            self._image_transform_view = ImageTransformView(space=self.space,
                                                            activate_context=self.glcanvas.activate_context,
                                                            image_view_model=image,
                                                            transform_controller=self.transform_controller,
                                                            gl_funcs=self._glpanel._gl_funcs)  # type: ignore[arg-type]
            self._wire_tile_mesh_repaint(self._image_transform_view)
            self.mark_image_layer_dirty()
            if self._retained_image_buffer is not None:
                self._retained_image_buffer.invalidate_color()
            print(f'Added image view model {name} to {self.view_type.value} view')

        # Use QTimer to call center_camera after the widget is fully initialized
        QTimer.singleShot(0, self.center_camera)

    def _handle_remove_imageviewmodel_event(self, name: str):
        """Process a remove event from the imageviewmodel manager"""
        self._image_transform_view = None

    def create_objects(self, context: PyQt6.QtGui.QOpenGLContext):
        """create opengl objects when opengl is initialized
        
        Args:
            context: The OpenGL context that was just created and is now current
        """
        if self._image_transform_view is not None:
            self._image_transform_view.create_objects()  # type: ignore[attr-defined]

        if self._transform_controller_view is None:
            self._transform_controller_view = TransformControllerView(transform_controller=self.transform_controller)
            BinarySelectionMapper(self._selected_points,
                                  lambda: getattr(self._transform_controller_view, 'selected'),
                                  lambda value: setattr(self._transform_controller_view, 'selected', value),
                                  point_count=lambda: len(self.transform_controller.points),
                                  repaint=lambda: self._glpanel.update())
            # Activate command directly - no need to defer as context is already active
            self.activate_command()
            if self.view_type == ViewType.Composite:
                QTimer.singleShot(0, self._glpanel.update)

    def _glyph_timer_busy(self) -> tuple[bool, bool]:
        """Return whether a point queue and a registration job are busy."""
        from pyre.registration_job import get_registration_job_runner

        return bool(self._transform_controller.busy_point_ids), get_registration_job_runner().busy

    def _on_busy_points_changed(self, controller: TransformController, ids: frozenset[int]) -> None:
        """Repaint immediately so busy glyphs appear without waiting for the blink timer."""
        self._registration_roi_fade.sync(ids, time.monotonic())
        self.glcanvas.update()

    def _draw_registration_roi_overlay(self, view_proj: NDArray[np.floating]) -> None:
        """Draw fading phase-correlation cells on composite for queued busy points."""
        controller = self.transform_controller
        if controller is None:
            return
        now = time.monotonic()
        busy_ids = controller.busy_point_ids
        self._registration_roi_fade.sync(busy_ids, now)
        alignment_area = controller.registration_alignment_area
        if alignment_area is None:
            alignment_area = self._settings.stos.point_registration.alignment_area_shape
        overlays = phase_correlation_roi_overlays(
            busy_ids=busy_ids,
            started_at=self._registration_roi_fade.started_at,
            index_for_id=controller.index_for_point_id,
            target_points_yx=controller.TargetPoints,
            alignment_area_yx_shape=alignment_area,
            now=now,
        )
        draw_registration_roi_overlays(view_proj, overlays)

    def on_timer_singleshot(self):
        """Timer callback that reschedules itself - workaround for repeating timer issues"""
        try:
            self.DebugTickCounter += 1
            point_queue_busy, job_busy = self._glyph_timer_busy()
            if glyph_timer_needs_paint(
                    has_selection=bool(self._selected_points),
                    blink_phase_changed=selected_blink_phase() != self._painted_blink_phase,
                    point_queue_busy=point_queue_busy,
                    job_busy=job_busy):
                # Blink only control-point glyphs; reuse the retained texture background.
                self.glcanvas.update()
            QTimer.singleShot(
                glyph_timer_interval_ms(point_queue_busy=point_queue_busy, job_busy=job_busy),
                self.on_timer_singleshot)
        except Exception as e:
            print(f"ERROR in on_timer_singleshot for {self.view_type.value}: {e}")
            import traceback
            traceback.print_exc()

    def on_timer(self):
        """Legacy timer callback - kept for compatibility"""
        self.DebugTickCounter += 1
        self.glcanvas.update()
        return

    def center_camera(self):
        """
        Center the camera at whatever interesting thing this class displays
        """
        if self.camera is None:
            return
        if self._image_transform_view is None or self._image_transform_view.width is None:
            self.camera.lookat = (0, 0)
            self.camera.scale = 1.0
            return

        center = (self._image_transform_view.height / 2.0, self._image_transform_view.width / 2.0)  # type: ignore[operator]
        self.camera.lookat = center

        width_scale = self.width() / self._image_transform_view.width  # type: ignore[operator]
        height_scale = self.height() / self._image_transform_view.height  # type: ignore[operator]

        self.camera.scale = min(width_scale, height_scale)

    def _LabelPreamble(self) -> str:
        return "Source: " if self.space == Space.Source else "Target: "

    def OnImageViewModelChanged(self, space: pyre.Space):
        """Called when the image view model changes"""
        if space != self.space:
            return
        imageviewmodel = self._imageviewmodel_manager[space]
        self.image_transform_view.image_view_model = imageviewmodel  # type: ignore[attr-defined, union-attr]

        self.center_camera()
        self.mark_image_layer_dirty()
        self.glcanvas.update()

    def onTransformChanged(self):
        """Handle transform changes and prefetch visible tile meshes."""
        super().onTransformChanged()
        # Composite sub-views rebuild via their own OnTransformChanged (source is eager
        # full-grid). Avoid a second full mesh rebuild here.
        if isinstance(self._image_transform_view, CompositeTransformView):
            return
        self._update_visible_tile_meshes()

    def onCameraChanged(self):
        """Handle camera changes and prefetch visible tile meshes."""
        self.mark_image_layer_dirty()
        super().onCameraChanged()
        # Composite FBO meshes are not view-dependent (full grid); skip on pan/zoom.
        if isinstance(self._image_transform_view, CompositeTransformView):
            return
        self._update_visible_tile_meshes()

    def _mesh_visible_bounds(self) -> nornir_imageregistration.Rectangle | None:
        """Return the viewport rectangle used for lazy tile mesh builds."""
        if self.camera is None:
            return None
        gl_h, gl_w = self._glpanel.height(), self._glpanel.width()
        if gl_w <= 0 or gl_h <= 0:
            return None
        self.camera.focus(gl_w, gl_h)
        bounding_box = self.camera.VisibleImageBoundingBox
        if self.view_type == ViewType.Composite and self.transform_controller is not None:
            _, bounding_box = resolve_composite_display_draw_params(
                self.camera,
                self.transform_controller,
                (gl_h, gl_w),
            )
        return bounding_box

    def _request_image_repaint(self) -> None:
        """Mark the texture layer dirty and request a GL update."""
        self.mark_image_layer_dirty()
        self._glpanel.update()

    def _wire_tile_mesh_repaint(self, view: object) -> None:
        """Connect lazy mesh continuation callbacks to this panel's repaint."""
        repaint = self._request_image_repaint
        # CompositeTransformView fans the assignment out to its sub-views itself, so this
        # no longer reaches into their private attributes to repair a stale capture. (#167)
        if hasattr(view, 'repaint_callback'):
            view.repaint_callback = repaint  # type: ignore[attr-defined]

    def _update_visible_tile_meshes(self) -> None:
        """Prefetch tile meshes for the current camera viewport."""
        bounds = self._mesh_visible_bounds()
        if bounds is None or self._image_transform_view is None:
            return
        if isinstance(self._image_transform_view, CompositeTransformView):
            # Full-grid budgeted builds: display-space bounds are not a reliable cull for
            # warped composite source tiles (and incorrectly crop the target layer).
            for sub_view in (
                    self._image_transform_view._source_image_view,
                    self._image_transform_view._target_image_view,
            ):
                if sub_view is not None:
                    sub_view.update_visible_tile_meshes(None, margin_tiles=1)  # type: ignore[attr-defined]
        else:
            self._image_transform_view.update_visible_tile_meshes(bounds, margin_tiles=1)  # type: ignore[union-attr]

    def lookatfixedpoint(self, point, scale):
        """Look at a point specified in Target (control / fixed) space.

        Source and Composite cameras store lookat in Source space, so the point
        is InverseTransformed before applying. Target cameras use the point as-is.
        """
        point = camera_lookat_from_target_space(
            self.transform_controller, point, self.space)

        super(ImageTransformViewPanel, self).lookatfixedpoint(point, scale)  # type: ignore[arg-type]

    @property
    def _draws_target_points(self) -> bool:
        """True when this panel draws control points at their target positions."""
        return self._view_type == ViewType.Composite or self.space == Space.Target

    def _view_frame(self) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]] | None:
        """(center, visible size, window size) of the drawn view, all (Y, X); None when it cannot be mapped."""
        if self.camera is None:
            return None
        lookat = self.camera.lookat
        if self._view_type == ViewType.Composite:
            # The Composite camera looks at a source point but draws in target space.
            try:
                lookat = display_lookat_for_composite(self.camera, self._transform_controller)
            except Exception:
                return None
        center, view_size, window_size = (np.asarray(value, dtype=np.float64) for value in (
            lookat, self.camera.visible_world_size, self.camera.window_size))
        return center, view_size, window_size

    def point_at_widget_xy(self, x: float, y: float) -> NDArray[np.floating] | None:
        """The (Y, X) point this panel draws at a Qt widget position; inverse of ``widget_xy``."""
        frame = self._view_frame()
        if frame is None:
            return None
        center, view_size, window_size = frame
        return center + (np.array([1.0 - y / window_size[0], x / window_size[1]]) - 0.5) * view_size

    def widget_xy(self, points_yx: NDArray[np.floating]) -> NDArray[np.floating] | None:
        """Qt widget (x, y) of points in the coordinates this panel draws; None when it cannot be mapped."""
        frame = self._view_frame()
        if frame is None:
            return None
        center, view_size, window_size = frame
        points = nornir_imageregistration.EnsureNumpyArray(points_yx, dtype=np.float64)
        fraction = (points - center) / view_size + 0.5
        return np.column_stack((fraction[:, 1] * window_size[1], (1.0 - fraction[:, 0]) * window_size[0]))

    @property
    def _tear_preview(self) -> TearPreview | None:
        """The line being placed in this panel."""
        return getattr(self._command, 'preview', None)  # Only DrawTearCommand has one.

    def _has_overlay(self) -> bool:
        display = self._transform_controller.mesh_display
        return bool(self._settings.ui.show_control_point_ids or display.tears or self._tear_preview is not None
                    or (self.show_lines and display.highlighted_line is not None))

    def _paint_overlay(self, painter: PyQt6.QtGui.QPainter) -> None:
        """Paint what lies on top of the image: tears, the highlighted mesh line, and point ids."""
        painter.setRenderHint(PyQt6.QtGui.QPainter.RenderHint.Antialiasing)
        self._paint_tears(painter)
        self._paint_highlighted_line(painter)
        self._paint_control_point_id_overlay(painter)

    def _paint_tears(self, painter: PyQt6.QtGui.QPainter) -> None:
        display = self._transform_controller.mesh_display
        painter.setPen(PyQt6.QtGui.QPen(PyQt6.QtGui.QColor(*TEAR_LINE_RGB), OVERLAY_LINE_WIDTH_PX))
        for tear in display.tears:
            line = display.tear_points(tear, Space.Target if self._draws_target_points else Space.Source)
            if line is not None:
                self._paint_tear_line(painter, line)
        hovered = getattr(self._command, 'hovered_tear_vertex', None)  # Only DefaultTransformCommand has one.
        if hovered is not None:
            self._paint_vertex_ring(painter, hovered)
        preview = self._tear_preview
        if preview is None:
            return
        self._paint_tear_line(painter, preview.vertices)
        if preview.tip is None:
            return
        self._paint_tear_line(painter, np.vstack((preview.vertices[-1:], preview.tip)), vertices=False)
        tip = self.widget_xy(preview.tip[np.newaxis])
        if preview.snapped and tip is not None:
            # A dot where the existing tear would get a new vertex; a ring around a vertex it already has.
            if preview.adds_vertex:
                painter.setBrush(PyQt6.QtGui.QColor(*TEAR_LINE_RGB))
                painter.drawEllipse(PyQt6.QtCore.QPointF(*tip[0]), TEAR_VERTEX_RADIUS_PX, TEAR_VERTEX_RADIUS_PX)
            else:
                self._paint_vertex_ring(painter, preview.tip)

    def _paint_vertex_ring(self, painter: PyQt6.QtGui.QPainter, vertex: NDArray[np.floating]) -> None:
        """Ring the tear vertex a click would act on."""
        screen = self.widget_xy(vertex[np.newaxis])
        if screen is not None:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(PyQt6.QtCore.QPointF(*screen[0]), 2 * TEAR_VERTEX_RADIUS_PX, 2 * TEAR_VERTEX_RADIUS_PX)

    def _paint_tear_line(self, painter: PyQt6.QtGui.QPainter, line: NDArray[np.floating],
                         vertices: bool = True) -> None:
        """Draw a tear and the vertices that can be clicked."""
        screen = self.widget_xy(line)
        if screen is None:
            return
        points = [PyQt6.QtCore.QPointF(x, y) for x, y in screen]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolyline(PyQt6.QtGui.QPolygonF(points))
        if vertices:
            painter.setBrush(PyQt6.QtGui.QColor(*TEAR_LINE_RGB))
            for point in points:
                painter.drawEllipse(point, TEAR_VERTEX_RADIUS_PX, TEAR_VERTEX_RADIUS_PX)

    def _paint_highlighted_line(self, painter: PyQt6.QtGui.QPainter) -> None:
        """Draw the picked mesh line blue at one control point and red at the other, the same in every window."""
        ends = self._transform_controller.mesh_display.highlighted_line
        if ends is None or not self.show_lines:
            return
        controller = self._transform_controller
        points = nornir_imageregistration.EnsureNumpyArray(
            controller.TargetPoints if self._draws_target_points else controller.SourcePoints)
        screen = self.widget_xy(points[list(ends)])
        if screen is None:
            return
        start, end = (PyQt6.QtCore.QPointF(x, y) for x, y in screen)
        gradient = PyQt6.QtGui.QLinearGradient(start, end)
        gradient.setColorAt(0.0, PyQt6.QtGui.QColor(*HIGHLIGHT_START_RGB))
        gradient.setColorAt(1.0, PyQt6.QtGui.QColor(*HIGHLIGHT_END_RGB))
        painter.setPen(PyQt6.QtGui.QPen(PyQt6.QtGui.QBrush(gradient), HIGHLIGHT_LINE_WIDTH_PX))
        painter.drawLine(start, end)

    def _paint_control_point_id_overlay(self, painter: PyQt6.QtGui.QPainter) -> None:
        """Debug aid: draw each control point's session ID next to its glyph.

        Gated behind settings.ui.show_control_point_ids.

        Points array layout: [[TargetY, TargetX, SourceY, SourceX], ...]
        GL shader selects: tween=0 → point_source_offset (cols 2,3) for Source panel,
                           tween=1 → point_target_offset (cols 0,1) for Target panel.
        Composite panel draws glyphs at Target coords (cols 0,1) via
        composite_control_point_draw_rows, using a display-space lookat.
        """
        if not self._settings.ui.show_control_point_ids:
            return
        if self.camera is None or self._transform_controller is None:
            return

        points = self._transform_controller.points  # Nx4: TargetY, TargetX, SourceY, SourceX
        if points.shape[0] == 0:
            return

        screen = self.widget_xy(points[:, 0:2] if self._draws_target_points else points[:, 2:4])
        if screen is None:
            return

        font = PyQt6.QtGui.QFont(painter.font())
        font.setBold(True)
        font.setPointSize(max(font.pointSize(), 10))
        painter.setFont(font)

        LEADER = 4
        for row_index in range(points.shape[0]):
            point_id = self._transform_controller.point_id_for_index(row_index)
            if point_id is None:
                continue
            qt_x, qt_y = int(screen[row_index, 0]) + LEADER, int(screen[row_index, 1]) - LEADER
            text = str(point_id)
            painter.setPen(PyQt6.QtGui.QColor(0, 0, 0))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                painter.drawText(qt_x + dx, qt_y + dy, text)
            painter.setPen(PyQt6.QtGui.QColor(255, 255, 0))
            painter.drawText(qt_x, qt_y, text)

    def draw(self):
        """Region is [x,y,TextureWidth,TextureHeight] indicating where the image should be drawn on the window"""
        if self.camera is None:
            return

        if self.width() == 0 or self.height() == 0:
            return

        self.camera.focus(self._glpanel.width(), self._glpanel.height())

        self._glpanel.activate_context()

        composite_view_proj = None
        if self._image_transform_view is not None:
            gl_h, gl_w = self._glpanel.height(), self._glpanel.width()
            bounding_box = self.camera.VisibleImageBoundingBox
            view_proj = self.camera.view_proj
            draw_space = self.space
            ratio = self._glpanel.devicePixelRatio()
            overlay_viewport_size = (int(gl_w * ratio), int(gl_h * ratio))
            if self.view_type == ViewType.Composite and self.transform_controller is not None:
                # Use logical GL size for view_proj so mouse pan stays 1:1 with on-screen motion.
                # Physical pixels are only for FBO/viewport fill via overlay_viewport_size.
                view_proj, bounding_box = resolve_composite_display_draw_params(
                    self.camera,
                    self.transform_controller,
                    (gl_h, gl_w),
                )
                composite_view_proj = view_proj
                draw_space = Space.Target

            SetDrawTextureState(self._glpanel._gl_funcs)  # type: ignore[arg-type]

            # Use GL panel size so viewport/FBO match the actual drawing surface.
            # Pass the widget's default FBO so composite overlay draws to the widget (QOpenGLWidget uses an internal FBO, not 0).
            # Pass physical viewport size so composite overlay fills the widget after resize/hi-DPI (resizeGL uses physical pixels).
            default_fbo = self._glpanel.defaultFramebufferObject()
            ov_w, ov_h = overlay_viewport_size
            draw_kwargs: dict[str, object] = {
                "space": draw_space,
                "client_size": (gl_h, gl_w),
                "bounding_box": bounding_box,
                "default_fbo": default_fbo,
                "overlay_viewport_size": overlay_viewport_size,
                "show_mesh_lines": self.show_lines,
                "view_type": self.view_type,
            }
            refill_source = self._image_layer_dirty
            refill_target = self._image_layer_dirty
            if (
                    self.view_type == ViewType.Composite
                    and self.transform_controller is not None
                    and self.transform_controller.freeze_composite_display_during_point_drag()
                    and not self._image_layer_dirty
            ):
                # Glyph-timer paints must not refill FBOs (avoids UI-thread Transform
                # while a worker owns CUDA). Camera pan sets _image_layer_dirty and
                # must still refill so the images follow the view.
                refill_target = False
                if (
                        self.transform_controller.busy_point_ids
                        or self.transform_controller.registration_apply_in_progress
                ):
                    refill_source = False
            if isinstance(self._image_transform_view, CompositeTransformView):
                draw_kwargs["refill_source_layer"] = refill_source
                draw_kwargs["refill_target_layer"] = refill_target
                self._image_transform_view.draw(view_proj, **draw_kwargs)
                self._image_layer_dirty = False
            else:
                self._draw_retained_image_layer(
                    view_proj, draw_kwargs, default_fbo, ov_w, ov_h, refill_source)
                self._image_layer_dirty = False

            ClearDrawTextureState(self._glpanel._gl_funcs)  # type: ignore[arg-type]

        if self._transform_controller_view is not None:
            point_scale = (1 / self.camera.scale) * self.control_point_scale
            cp_view_proj = self.camera.view_proj
            if self.view_type == ViewType.Composite and self.transform_controller is not None:
                if composite_view_proj is not None:
                    cp_view_proj = composite_view_proj
                else:
                    gl_h, gl_w = self._glpanel.height(), self._glpanel.width()
                    cp_view_proj, _ = resolve_composite_display_draw_params(
                        self.camera,
                        self.transform_controller,
                        (gl_h, gl_w),
                    )
            if should_draw_registration_roi(self.view_type):
                self._draw_registration_roi_overlay(cp_view_proj)
            self._painted_blink_phase = selected_blink_phase()
            self._transform_controller_view.draw(
                cp_view_proj,
                tween=ControlPointMap.draw_tween_for_pyre_space(self.space),
                scale_factor=point_scale,
                blink_phase=self._painted_blink_phase,
                display_point_rows=composite_control_point_draw_rows(
                    self.transform_controller, self.space)
                if self.view_type == ViewType.Composite and self.transform_controller is not None
                else None,
            )
