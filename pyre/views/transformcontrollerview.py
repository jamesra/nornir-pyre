from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QOpenGLContext
import math
import time
import numpy as np
from numpy.typing import NDArray
from typing import AbstractSet, Sequence, Iterable, Callable
from dependency_injector.wiring import Provide

from PyQt6.QtOpenGL import QOpenGLFunctions_4_1_Core as QOpenGLFunctions

from nornir_imageregistration import ITransform
import pyre
from pyre.observable import ObservableSet, ObservedAction
from pyre.container import IContainer
from pyre.display_palette import colorblind_display_enabled
from pyre.settings.app import AppSettings
from pyre.controllers import TransformController
from pyre.space import Space
from pyre.views.pointview import PointView
import pyre.controllers
from pyre.interfaces.managers.buffertype import BufferType

POINT_INSTANCE_IDLE = 0.0
POINT_INSTANCE_BUSY = 2.0
# One revolution per second for the busy comet arc around queued points.
BUSY_GLYPH_SPIN_RAD_PER_SEC = 2.0 * math.pi
# 2 Hz on/off. Slower than this (e.g. 1 Hz) reads as a pulse, not a blink.
SELECTED_BLINK_HALF_PERIOD_S = 0.25


def selected_blink_phase(now: float | None = None) -> int:
    """Return 0 or 1 for selected-glyph blink at :data:`SELECTED_BLINK_HALF_PERIOD_S`."""
    t = time.monotonic() if now is None else now
    return int(t / SELECTED_BLINK_HALF_PERIOD_S) % 2


def control_point_instance_states(
        n: int,
        selection_mask: NDArray[np.bool_] | None,
        busy_indices: Iterable[int],
        blink_phase: int,
) -> NDArray[np.float32]:
    """Per-instance glyph state: 0 idle, 0/1 selected blink, 2 busy (overrides)."""
    tex = np.zeros((n, 1), dtype=np.float32)
    if n <= 0:
        return tex
    if selection_mask is not None and selection_mask.shape[0] == n:
        tex[selection_mask, 0] = float(blink_phase % 2)
    busy = [int(index) for index in busy_indices if 0 <= int(index) < n]
    if busy:
        tex[np.asarray(busy, dtype=np.intp), 0] = POINT_INSTANCE_BUSY
    return tex


class BinarySelectionMapper:
    """Maps an observable set of integers to a binary ndarray"""
    _selection: ObservableSet[int]
    _setter: Callable[[NDArray[np.bool_]], None]
    _point_count: Callable[[], int]
    _repaint: Callable[[], None] | None

    def __init__(self, selection: ObservableSet[int],
                 getter: Callable[[], NDArray[np.bool_]],
                 setter: Callable[[NDArray[np.bool_]], None],
                 point_count: Callable[[], int],
                 repaint: Callable[[], None] | None = None):
        self._selection = selection
        self._getter = getter
        self._setter = setter
        self._point_count = point_count
        self._repaint = repaint
        self._selection.add_observer(self._OnSelectionChanged)

    def _OnSelectionChanged(self, obj: ObservableSet[int], action: ObservedAction, indicies: AbstractSet[int] | None):
        """Converts the set of integers to a binary array with the integer values set to true"""
        length = self._point_count()
        if length == 0:
            return

        selected = np.zeros(length, dtype=bool)
        if len(obj) == 0:
            self._setter(selected)
            if self._repaint is not None:
                self._repaint()
            return

        index = TransformController._ensure_numpy_friendly_index(set(obj))

        if isinstance(index, int):
            if index >= length:
                return
        elif np.any(index >= length):
            return

        selected[index] = True
        self._setter(selected)
        if self._repaint is not None:
            self._repaint()


class TransformControllerView:
    """Renders the control points of a transform"""
    _transform_controller: pyre.controllers.TransformController | None
    _controlpoint_view: PointView | None
    _transformglbuffer_manager: pyre.interfaces.managers.ITransformControllerGLBufferManager = Provide[  # type: ignore[attr-defined]
        IContainer.transform_gl_buffer_manager]
    _gl_context_manager: pyre.interfaces.managers.IGLContextManager = Provide[IContainer.glcontext_manager]  # type: ignore[attr-defined]
    _settings: AppSettings = Provide[IContainer.settings]  # type: ignore[assignment]

    _initialized: bool = False

    _gl_funcs: QOpenGLFunctions | None = None
    _selection_mask: NDArray[np.bool_] | None = None

    @property
    def gl_funcs(self) -> QOpenGLFunctions:
        """The OpenGL functions used to create the frame buffer"""
        if self._gl_funcs is None:
            self._gl_funcs = QOpenGLFunctions()
            self._gl_funcs.initializeOpenGLFunctions()
        return self._gl_funcs

    def __init__(self,
                 transform_controller: pyre.controllers.TransformController | None,
                 gl_funcs: QOpenGLFunctions | None = None,
                 ):
        """
        :param transform_controller:
        :param selected_points: A set indicating which points are selected.  If None, no points are selectable.
        selected points at index 1
        """
        self._gl_funcs = gl_funcs
        self._controlpoint_view = None
        self._transform_controller = transform_controller
        self._transform_controller.AddOnChangeEventListener(self._OnTransformChange)  # type: ignore[union-attr]
        self._transform_controller.AddOnPointMovedEventListener(self._OnPointMoved)  # type: ignore[union-attr]
        self._transform_controller.AddOnModelReplacedEventListener(self._OnTransformModelReplaced)  # type: ignore[union-attr]
        self._transform_controller.AddOnBusyPointsChanged(self._OnBusyPointsChanged)  # type: ignore[union-attr]
        self._initialized = False
        self._gl_context_manager.add_glcontext_added_event_listener(self.create_objects)
        # pyre.state.currentStosConfig.AddOnTransformControllerChangeEventListener(self._OnTransformControllerChange)

    def create_objects(self, context: QOpenGLContext):
        """"Creates opengl objects when opengl is initialized
        
        Args:
            context: The OpenGL context that was just created. This should already be current
                    when this method is called thanks to GLContextManager ensuring context activation.
        """
        if self._initialized:
            return True

        # Validate the provided context (it should already be current)
        if not context or not context.isValid():
            raise RuntimeError("OpenGL context is not valid")

        # Verify context is current (should be guaranteed by GLContextManager)
        current = QOpenGLContext.currentContext()
        if current != context:
            print(f"Warning: Expected context {context} but current is {current}")

        # Check if buffers are initialized - they may not be ready yet if context was just created
        if self._transform_controller is None:
            print("Warning: Transform controller is None, cannot create objects")
            return False
            
        # Check if buffers are initialized
        if self._transform_controller not in self._transformglbuffer_manager:
            print(f"Warning: Transform controller {self._transform_controller} not in buffer manager yet")
            return False

        buffers = self._transformglbuffer_manager[self._transform_controller]
        if buffers is None:
            print(f"Warning: Buffers not initialized for transform controller {self._transform_controller}, deferring object creation")
            return False

        self._initialized = True
        self._gl_context_manager.remove_glcontext_added_event_listener(self.create_objects)

        glcontrolpointbuffer = self._transformglbuffer_manager.get_glbuffer(
            self._transform_controller,
            BufferType.ControlPoint)
        glselectionbuffer = self._transformglbuffer_manager.get_glbuffer(
            self._transform_controller,
            BufferType.Selection)
        self._controlpoint_view = PointView(points=glcontrolpointbuffer,
                                            texture_indicies=glselectionbuffer,
                                            texture_array=pyre.resources.pointtextures.PointArray,
                                            gl_funcs=self.gl_funcs)
        # Sync current controller points into the shared buffer (handles transform loaded after context creation)
        self._controlpoint_view.points = self._transform_controller.points
        if self._selection_mask is not None:
            self._apply_selection_texture(0)
        # Deferred sync so we pick up points if transform is set in same tick after context creation
        QTimer.singleShot(0, self._sync_control_points_from_controller)


    def _sync_control_points_from_controller(self):
        """Sync controller points into the control point view buffer (safe to call deferred)."""
        if self._controlpoint_view is not None and self._transform_controller is not None:
            self._controlpoint_view.points = self._transform_controller.points
            if self._selection_mask is not None:
                self._apply_selection_texture(0)

    def _OnTransformControllerChange(self, new_transform_controller: pyre.controllers.TransformController | None):
        if self._transform_controller is not None:
            self._transform_controller.RemoveOnChangeEventListener(self._OnTransformChange)
            self._transform_controller.RemoveOnPointMovedEventListener(self._OnPointMoved)

        self._transform_controller = new_transform_controller

        if self._transform_controller is not None:
            self._transform_controller.AddOnChangeEventListener(self._OnTransformChange)
            self._transform_controller.AddOnPointMovedEventListener(self._OnPointMoved)

    def _OnPointMoved(self, controller: TransformController, indices: NDArray[np.integer]):
        """Update control point GL buffer during drag without a full transform refresh."""
        if self._controlpoint_view is None:
            return
        self._controlpoint_view.points = controller.points
        if self._selection_mask is not None:
            self._apply_selection_texture(0)

    @staticmethod
    def _control_point_buffer_is_current(buf_points: NDArray[np.floating] | None,
                                         tc_points: NDArray[np.floating]) -> bool:
        """True when the GL control-point buffer already holds *tc_points*.

        The buffer stores XY-swapped rows (see `PointView.points`) while the controller
        reports YX. `swap_columns_to_XY` is its own inverse, so applying it to the buffer
        brings both sides into YX. Comparing the two spaces directly, as this check used to,
        agreed only when every point had y == x, so an unchanged transform still re-uploaded
        the entire control-point buffer. (#160)
        """
        if buf_points is None or buf_points.ndim != 2 or buf_points.shape[1] != 4:
            return False
        # Length is checked before allclose: the buffer may be a stale empty.
        if buf_points.shape[0] != tc_points.shape[0]:
            return False
        buf_yx = TransformController.swap_columns_to_XY(buf_points)
        return bool(np.allclose(buf_yx, tc_points))

    def _OnTransformChange(self, controller: TransformController | None = None, *args, **kwargs):
        if self._controlpoint_view is None:
            return
        tc = controller if controller is not None else self._transform_controller
        if tc is not None and tc.interactive_edit_in_progress:
            return

        tc_points = self._transform_controller.points  # type: ignore[union-attr]
        buf_points = self._controlpoint_view.points

        reset_selection = len(self._controlpoint_view.texture_index) != self._controlpoint_view.num_points

        # Uploading is what re-aligns the texture buffer with the point count, so a pending
        # reset must not be skipped even when the positions themselves are unchanged.
        if not reset_selection and self._control_point_buffer_is_current(buf_points, tc_points):
            return

        self._controlpoint_view.points = self._transform_controller.points  # type: ignore[union-attr]

        if reset_selection:
            self.selected = None

    def _OnTransformModelReplaced(self, controller: TransformController, old: ITransform, new: ITransform):
        """The transform model object has changed.  Reset everything"""
        if self._controlpoint_view is None:
            return

        self._controlpoint_view.points = self._transform_controller.points  # type: ignore[union-attr]
        self.selected = None

    def _OnBusyPointsChanged(self, controller: TransformController, ids: frozenset[int]) -> None:
        """Refresh glyph state without a mesh rebuild."""
        if self._controlpoint_view is None:
            return
        self._apply_selection_texture(0)

    def _apply_selection_texture(self, blink_phase: int) -> None:
        """Write instance states: selected blink, then busy override."""
        if self._controlpoint_view is None:
            return

        n = self._controlpoint_view.num_points
        if n == 0:
            return

        busy_indices: Iterable[int] = ()
        if self._transform_controller is not None:
            busy_indices = self._transform_controller.busy_point_indices
        tex = control_point_instance_states(
            n, self._selection_mask, busy_indices, blink_phase)
        self._controlpoint_view.texture_index = tex

    @property
    def selected(self) -> NDArray[np.bool_]:
        if self._selection_mask is not None:
            return self._selection_mask
        return self._controlpoint_view.texture_index.astype(bool)  # type: ignore[union-attr]

    @selected.setter
    def selected(self, value: NDArray[np.bool_] | NDArray[np.integer] | None):
        """
        Set the selected control points
        :param value: Passing None will deselect all points, otherwise a boolean or integer array representing the texture index that should be used for points
        :return:
        """
        if value is None:
            self._selection_mask = None
            self._apply_selection_texture(0)
            return

        if self._controlpoint_view is not None and value.shape[0] != self._controlpoint_view.num_points:
            # The selection can change before the point buffer catches up with added, removed or virtual points.
            self._selection_mask = None
            self._sync_control_points_from_controller()

        if self._controlpoint_view is not None and value.shape[0] != self._controlpoint_view.num_points:  # type: ignore[union-attr]
            raise ValueError("Selected array must have the same number of elements as the control points")

        if value.dtype == np.integer:
            if self._controlpoint_view is not None and max(value) >= self._controlpoint_view.num_textures:  # type: ignore[union-attr]
                raise ValueError(
                    "Selected array of integer values contains indices larger than the number of textures in texture array")
            if min(value) < 0:
                raise ValueError("Selected array of integer values contains indices that are negative")
            self._selection_mask = value.astype(bool)
        else:
            self._selection_mask = np.asarray(value, dtype=bool).copy()

        self._apply_selection_texture(0)

    def set_selected_by_index(self, index: Iterable[int] | NDArray[np.integer]):
        """Converts passed sequences of integers into a boolean array where values at the index are true"""
        selected = np.zeros(self._controlpoint_view.num_points, dtype=bool)  # type: ignore[union-attr]
        np_index = TransformController._ensure_numpy_friendly_index(index)  # type: ignore[arg-type]

        if np.any(np_index >= self._controlpoint_view.num_points):  # type: ignore[union-attr]
            raise ValueError("Selected index is out of bounds")

        selected[np_index] = True  # type: ignore[index]
        self.selected = selected

    def draw(self, model_view_proj_matrix: NDArray[np.floating], tween: float, scale_factor: float,
             blink_phase: int = 0,
             display_point_rows: NDArray[np.floating] | None = None):
        if self._controlpoint_view is None:
            return

        # Sync points when GL context is current (deferred sync may have run without context)
        n_controller = len(self._transform_controller.points)  # type: ignore[union-attr]
        n_buffer = len(self._controlpoint_view.points)
        if n_buffer != n_controller:
            self._controlpoint_view.points = self._transform_controller.points  # type: ignore[union-attr]

        self._controlpoint_view.texture = pyre.resources.pointtextures.point_array_for(
            colorblind_display_enabled(self._settings))

        if display_point_rows is not None:
            self._controlpoint_view.points = display_point_rows
            try:
                self._apply_selection_texture(blink_phase)
                self._controlpoint_view.draw(
                    model_view_proj_matrix, tween, scale_factor,
                    busy_angle=time.monotonic() * BUSY_GLYPH_SPIN_RAD_PER_SEC)
            finally:
                self._controlpoint_view.points = self._transform_controller.points  # type: ignore[union-attr]
            return

        self._apply_selection_texture(blink_phase)
        self._controlpoint_view.draw(
            model_view_proj_matrix, tween, scale_factor,
            busy_angle=time.monotonic() * BUSY_GLYPH_SPIN_RAD_PER_SEC)

