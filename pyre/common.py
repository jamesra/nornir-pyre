'''
Created on Oct 16, 2012

@author: u0490822
'''
import logging
import tempfile
import copy
import threading
from typing import TYPE_CHECKING, Iterable, NamedTuple, Sequence

logger = logging.getLogger(__name__)

from dependency_injector.wiring import Provide, inject
import numpy
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from PyQt6.QtWidgets import QWidget

import nornir_imageregistration
from nornir_imageregistration import cp
from nornir_imageregistration import ITransform, PointLike, AreaLike, ImageStats, StosFile
from nornir_imageregistration.settings import StosBruteSettings, GridRefinement, SliceToSliceMethod
from nornir_imageregistration.transforms import IControlPoints
from nornir_imageregistration.transforms import utils as transform_utils
from nornir_imageregistration.refine_shared.progress import snapshot_transform_for_preview
import nornir_imageregistration.assemble as assemble
import nornir_imageregistration.stos_brute as stos
import nornir_pools
import pyre
from pyre.container import IContainer
from pyre.interfaces.managers import IImageManager, IWindowManager
from pyre.interfaces.managers.command_history import ICommandHistory
from pyre.interfaces.viewtype import ViewType
from pyre.controllers.transformcontroller import TransformController
from pyre.settings import AppSettings
from pyre.settings.app import BRUTE_LIMITED_LARGEST_DIMENSION, MASKED_RELAX_MIN_UNMASKED_DEFAULT
from pyre.space import Space
from pyre.stos_registration import normalize_rigid_transform_for_pyre_editing, resolve_source_and_target_image_data

if TYPE_CHECKING:
    from pyre.viewmodels.imageviewmodel import ImageViewModel


class WarpedImageExport(NamedTuple):
    """What Save Warped Image writes: the source image warped into the target image's space."""
    target_shape: tuple[int, ...]
    source_image: NDArray
    source_bpp: int | None  # Bits per pixel in the source image file, when it can be read


def image_file_bpp(image_fullpath: str | None) -> int | None:
    """Return the bits per pixel an image file stores, from its header, or None if unreadable.

    Bare 32-bit ``I``/``F`` files report 32 instead of being sized from their pixel values,
    which would read the whole image.
    """
    if not image_fullpath:
        return None
    try:
        with Image.open(image_fullpath) as image:
            if image.mode in ("I", "F"):
                return 32
            return int(np.dtype(nornir_imageregistration.dtype_for_pillow_image(image)).itemsize * 8)
    except (OSError, ValueError):
        return None


def warped_image_export_bpp(requested_bpp: int | None, source_bpp: int | None) -> int | None:
    """Return the bit depth to export; an 8-bit source is written as 8-bit, never 16-bit."""
    if source_bpp is not None and source_bpp <= 8:
        return 8
    return requested_bpp


def warped_image_export(source_view_model: 'ImageViewModel',
                        target_view_model: 'ImageViewModel') -> WarpedImageExport:
    """Collect the Save Warped Image inputs from the source and target image view models.

    ``Transform`` maps source to target, so the source image is warped onto a canvas the
    size of the target image (as ``TransformStos`` does with the mapped and control images).
    """
    return WarpedImageExport(
        target_shape=tuple(int(v) for v in target_view_model.Image.shape),
        source_image=source_view_model.Image,
        source_bpp=image_file_bpp(source_view_model.ImageFilename),
    )


def SaveRegisteredWarpedImage(
        fileFullPath: str,
        transform: ITransform,
        fixed_image_shape: Sequence[int],
        warpedImage: NDArray,
        bpp: int | None = None) -> None:
    """Save the warped image registered into fixed space to a file.

    :param bpp: Output bit depth, e.g. 8 for an 8-bit image.  None keeps the data's depth (16-bit for PNG).
    """
    registeredImage = AssembleHugeRegisteredWarpedImage(
        transform,
        fixed_image_shape,
        warpedImage,
    )
    nornir_imageregistration.SaveImage(fileFullPath, registeredImage, bpp=bpp)


def AssembleHugeRegisteredWarpedImage(
        transform: ITransform,
        fixedImageShape: NDArray | Sequence[int],
        warpedImage: NDArray) -> NDArray:
    """Apply transform to warped image and assemble into fixed space. Cuts image into tiles for large data."""
    shape = numpy.asarray(fixedImageShape, dtype=numpy.int64)
    return assemble.TransformImage(
        transform,
        shape,
        warpedImage,
        CropUndefined=False,
        interpolation_order=1,
        extrapolate=False,
        enforce_background_cval=0,
    )


def stos_image_dim_from_shape(shape: Sequence[int]) -> list[float]:
    """Build a STOS image dim tuple from ndarray shape (height, width)."""
    height, width = int(shape[0]), int(shape[1])
    return [1.0, 1.0, float(width), float(height)]


def build_stos_object_for_save(
        target_image_fullpath: str,
        source_image_fullpath: str,
        transform: ITransform,
        target_mask_fullpath: str | None = None,
        source_mask_fullpath: str | None = None,
        *,
        control_image_dim: list[float] | None = None,
        mapped_image_dim: list[float] | None = None,
) -> StosFile:
    """Snapshot transform and image paths on the main thread before background Save."""
    stos_obj = StosFile.Create(
        target_image_fullpath,
        source_image_fullpath,
        transform,
        target_mask_fullpath,
        source_mask_fullpath,
    )
    if control_image_dim is not None:
        stos_obj.ControlImageDim = list(control_image_dim)
    if mapped_image_dim is not None:
        stos_obj.MappedImageDim = list(mapped_image_dim)
    return stos_obj


def save_stos_object(stos_obj: StosFile, fullpath: str) -> str:
    """Write a prepared StosFile to disk. Safe to call from a worker thread."""
    stos_obj.Save(fullpath)
    return fullpath


def stos_image_dims_from_stos_config(
        stos_config,
) -> tuple[list[float] | None, list[float] | None]:
    """Return ``(ControlImageDim, MappedImageDim)`` from the loaded STOS view models.

    The STOS control image is the Target and the mapped image is the Source. This
    used to read them the other way round (in ``StosState`` the deprecated "Fixed"
    names hold Source), so Save STOS wrote swapped sizes whenever the two images
    differed, and grid transforms were written with the target size as their bounds.
    """
    target_dim: list[float] | None = None
    source_dim: list[float] | None = None
    if stos_config is None:
        return target_dim, source_dim
    source_vm = getattr(stos_config, "SourceImageViewModel", None)
    target_vm = getattr(stos_config, "TargetImageViewModel", None)
    if target_vm is not None and getattr(target_vm, "Image", None) is not None:
        target_dim = stos_image_dim_from_shape(target_vm.Image.shape)
    if source_vm is not None and getattr(source_vm, "Image", None) is not None:
        source_dim = stos_image_dim_from_shape(source_vm.Image.shape)
    return target_dim, source_dim


def SyncWindows(LookAt, scale: float, window_manager: IWindowManager) -> None:
    """Make all STOS windows look at the same spot with the same magnification.

    ``LookAt`` is in Target (control / fixed) space. Each window's
    ``lookatfixedpoint`` converts into that panel's camera space.

    ``window_manager`` must register ViewType Source, Target, and Composite.
    """
    if not (
        ViewType.Composite in window_manager
        and ViewType.Source in window_manager
        and ViewType.Target in window_manager
    ):
        raise ValueError("window_manager must register Source, Target, and Composite views")
    for vt in (ViewType.Composite, ViewType.Source, ViewType.Target):
        window_manager[vt].lookatfixedpoint(LookAt, scale)


def reset_stos_window_cameras(window_manager: IWindowManager) -> None:
    """Center Source/Target/Composite cameras on their images after a STOS load."""
    for vt in (ViewType.Source, ViewType.Target, ViewType.Composite):
        if vt not in window_manager:
            continue
        win = window_manager[vt]
        panel = getattr(win, "imagepanel", None)
        if panel is None:
            continue
        center = getattr(panel, "center_camera", None)
        if callable(center):
            center()
        glpanel = getattr(panel, "_glpanel", None)
        if glpanel is not None:
            glpanel.update()


def sync_stos_windows(LookAt, scale: float) -> None:
    """Sync cameras using the current :class:`pyre.state.StosState` window manager."""
    config = pyre.state.get_current_stos_config()
    if config is None or config.window_manager is None:
        raise RuntimeError("No STOS config with window_manager; cannot sync windows")
    SyncWindows(LookAt, scale, config.window_manager)


def repaint_peer_stos_gl_panels(
        window_manager: IWindowManager,
        exclude_gl_panel: QWidget | None = None) -> None:
    """Synchronously repaint visible STOS GL panels except the one driving the drag.

    QOpenGLWidget.update() on peer windows is often deferred until mouse release
    while another STOS panel holds the grab during translate drags.
    """
    from pyre.ui.windows.stoswindow import StosWindow

    for vt in (ViewType.Composite, ViewType.Source, ViewType.Target):
        if vt not in window_manager:
            continue
        win = window_manager[vt]
        if not isinstance(win, StosWindow) or not win.isVisible():
            continue
        glpanel = win.imagepanel.glcanvas
        if exclude_gl_panel is not None and glpanel is exclude_gl_panel:
            continue
        glpanel.repaint()

    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


# PROVISIONAL: refine-rigid search (+/- 7.5 deg in 1 deg steps at 1024 px), commit 1ccded6 with no
# recorded measurement; a refine-rigid success/time sweep over width, step and size would settle it.
REFINE_ANGLE_HALF_WIDTH_DEG: float = 7.5
REFINE_ANGLE_STEP_DEG: float = 1.0
REFINE_RIGID_LARGEST_DIMENSION: int = 1024


def build_refine_angle_grid_deg(
        center_angle_deg: float,
        half_width_deg: float = REFINE_ANGLE_HALF_WIDTH_DEG,
        step_deg: float = REFINE_ANGLE_STEP_DEG,
) -> NDArray[numpy.floating]:
    """Build an absolute angle search grid centered on ``center_angle_deg``."""
    return numpy.arange(
        center_angle_deg - half_width_deg,
        center_angle_deg + half_width_deg + step_deg * 0.5,
        step_deg,
        dtype=float,
    )


def _preserve_rigid_refine_attributes(
        result: ITransform,
        current: ITransform,
) -> ITransform:
    """Normalize result for editing; keep the current flip and rotation pivot."""
    result = normalize_rigid_transform_for_pyre_editing(result)
    current = normalize_rigid_transform_for_pyre_editing(current)
    if not isinstance(result, nornir_imageregistration.transforms.CenteredSimilarity2DTransform):
        result = nornir_imageregistration.transforms.ConvertRigidTransformToCenteredSimilarityTransform(
            result)

    current_flip = bool(getattr(current, "flip_ud", False))
    result_flip = bool(getattr(result, "flip_ud", False))
    # Local refine disables try_flipped; keep the user's flip unless brute changed it.
    if result_flip == current_flip or not result_flip:
        result._flip_ud = current_flip  # type: ignore[attr-defined]
    result._update_transform_matrix()  # type: ignore[attr-defined]

    # Move the pivot back to the user's interactive pivot without moving the mapping:
    # a bare pivot swap shifts the result by (I - R*s)(c_new - c_old).
    current_center = getattr(current, "source_space_center_of_rotation", None)
    if current_center is not None:
        result._pin_source_point_under_mutation(  # type: ignore[attr-defined]
            numpy.asarray(current_center, dtype=numpy.float32), lambda: None)
    else:
        result.OnTransformChanged()  # type: ignore[attr-defined]
    return result


@inject
def RefineRigidTransformLocal(
        current_transform: ITransform,
        search_angle: bool = False,
        source_image_key: str = "Source",
        target_image_key: str = "Target",
        image_manager: IImageManager = Provide[IContainer.image_manager],
        app_settings: AppSettings = Provide[IContainer.settings],
        cancel_event: threading.Event | None = None,
        progress_callback=None,
) -> ITransform | None:
    """BruteForce rigid refine of the whole section, seeded from the current transform.

    Images are downsampled so the largest dimension is ``REFINE_RIGID_LARGEST_DIMENSION``.
    Translation is searched over the whole section and scale is refined around the current
    scalar. When ``search_angle`` is False only the current angle is scored; when True the
    current angle ±``REFINE_ANGLE_HALF_WIDTH_DEG`` is searched.
    """
    if not isinstance(current_transform, nornir_imageregistration.IRigidTransform):
        raise TypeError("Local rigid refinement requires a rigid transform")

    current_transform = normalize_rigid_transform_for_pyre_editing(current_transform)
    if source_image_key not in image_manager:
        logger.warning("RefineRigidTransformLocal missing source image key=%s", source_image_key)
        return None
    if target_image_key not in image_manager:
        logger.warning("RefineRigidTransformLocal missing target image key=%s", target_image_key)
        return None

    stos_settings = app_settings.stos
    source_settings_path = (
        stos_settings.source_image.image_fullpath if stos_settings.source_image is not None else None
    )
    target_settings_path = (
        stos_settings.target_image.image_fullpath if stos_settings.target_image is not None else None
    )
    warped_image, fixed_image = resolve_source_and_target_image_data(
        image_manager=image_manager,
        source_image_key=source_image_key,
        target_image_key=target_image_key,
        stos_filename=stos_settings.stos_filename,
        settings_source_image_path=source_settings_path,
        settings_target_image_path=target_settings_path,
    )
    from pyre.image_contrast import contrast_for_space, contrasted_permutation_helper
    warped_image = contrasted_permutation_helper(warped_image, contrast_for_space(Space.Source, settings=app_settings))
    fixed_image = contrasted_permutation_helper(fixed_image, contrast_for_space(Space.Target, settings=app_settings))

    center_deg = float(numpy.degrees(getattr(current_transform, "angle", 0.0)))
    angles = build_refine_angle_grid_deg(center_deg) if search_angle else [center_deg]
    current_scale = float(getattr(current_transform, "scalar", 1.0))

    working_settings = copy.copy(stos_settings.brute_registration)
    working_settings.method = SliceToSliceMethod.BruteForce
    working_settings.angles = [float(a) for a in angles]
    working_settings.larget_dimension = REFINE_RIGID_LARGEST_DIMENSION
    working_settings.try_flipped = False
    working_settings.search_scale = True
    working_settings.initial_scale_hint = current_scale
    working_settings.estimated_scale_hint = None

    align_record = stos.SliceToSliceRigidRegistrationWithPreprocessedImages(
        source_image_data=warped_image,
        target_image_data=fixed_image,
        settings=working_settings,
        SingleThread=True,
        Cluster=False,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )
    logger.info("Local rigid refine alignment: %s", align_record)
    transform = align_record.ToImageTransform(
        source_image_shape=warped_image.shape,
        target_image_shape=fixed_image.shape,
    )
    return _preserve_rigid_refine_attributes(transform, current_transform)


def EstimateRigidScale(current_transform: ITransform,
                       cancel_event: threading.Event | None = None,
                       progress_callback=None,
                       **kwargs) -> float | None:
    """Measure the scale between the images at the current angle; None when the images are missing.

    The same search as Refine Translation and Scale (translation over the whole section, scale
    around the current one), but only its scale is returned.
    """
    refined = RefineRigidTransformLocal(current_transform=current_transform, search_angle=False,
                                        cancel_event=cancel_event, progress_callback=progress_callback,
                                        **kwargs)
    if refined is None:
        return None
    return float(getattr(refined, "scalar", 1.0))


def apply_rigid_scale(transform: ITransform, scale: float) -> None:
    """Set *transform*'s scale in place, keeping its rotation pivot where it is on the target.

    Angle, flip and the pivot's target position stay as they are, so only the size changes.
    """
    if not isinstance(transform, nornir_imageregistration.IRigidTransform) or not hasattr(transform, "_scalar"):
        raise TypeError("Estimate Scale needs a rigid transform with a scale")
    center = getattr(transform, "source_space_center_of_rotation", None)
    if center is None:
        raise TypeError("Estimate Scale needs a rigid transform with a rotation centre")

    def _set_scale() -> None:
        transform._scalar = float(scale)  # type: ignore[attr-defined]

    transform._pin_source_point_under_mutation(  # type: ignore[attr-defined]
        numpy.asarray(center, dtype=numpy.float32), _set_scale)


@inject
def RotateTranslateWarpedImage(source_image_key: str,
                               target_image_key: str,
                               settings: StosBruteSettings,
                               LimitImageSize: bool = False,
                               method: SliceToSliceMethod | None = None,
                               image_manager: IImageManager = Provide[IContainer.image_manager],
                               app_settings: AppSettings = Provide[IContainer.settings],
                               cancel_event: threading.Event | None = None,
                               progress_callback=None) -> ITransform | None:
    """Run rigid (rotate+translate) alignment between source and target images; returns ITransform or None if images missing."""
    logger.debug(
        "RotateTranslateWarpedImage entry source=%s target=%s method=%s",
        source_image_key,
        target_image_key,
        method if method is not None else settings.method,
    )
    if source_image_key not in image_manager:
        logger.warning("RotateTranslateWarpedImage missing source image key=%s", source_image_key)
        return

    if target_image_key not in image_manager:
        logger.warning("RotateTranslateWarpedImage missing target image key=%s", target_image_key)
        return

    stos_settings = app_settings.stos
    source_settings_path = (
        stos_settings.source_image.image_fullpath if stos_settings.source_image is not None else None
    )
    target_settings_path = (
        stos_settings.target_image.image_fullpath if stos_settings.target_image is not None else None
    )
    warped_image, fixed_image = resolve_source_and_target_image_data(
        image_manager=image_manager,
        source_image_key=source_image_key,
        target_image_key=target_image_key,
        stos_filename=stos_settings.stos_filename,
        settings_source_image_path=source_settings_path,
        settings_target_image_path=target_settings_path,
    )
    from pyre.image_contrast import contrast_for_space, contrasted_permutation_helper
    warped_image = contrasted_permutation_helper(warped_image, contrast_for_space(Space.Source, settings=app_settings))
    fixed_image = contrasted_permutation_helper(fixed_image, contrast_for_space(Space.Target, settings=app_settings))
    working_settings = copy.copy(settings)
    if method is not None:
        working_settings.method = method
    if LimitImageSize:
        working_settings.larget_dimension = BRUTE_LIMITED_LARGEST_DIMENSION
    alignRecord = stos.SliceToSliceRigidRegistrationWithPreprocessedImages(source_image_data=warped_image,
                                                                           target_image_data=fixed_image,
                                                                           settings=working_settings,
                                                                           SingleThread=True,
                                                                           Cluster=False,
                                                                           cancel_event=cancel_event,
                                                                           progress_callback=progress_callback,
                                                                           )
    # alignRecord = IrTools.alignment_record.AlignmentRecord((22.67, -4), 100, -132.5)
    logger.info("Alignment found: %s", alignRecord)
    spatial_transform = alignRecord.ToSpatialTransform(source_shape=warped_image.shape,
                                                       target_shape=fixed_image.shape)
    transform = alignRecord.ToImageTransform(source_image_shape=warped_image.shape,
                                             target_image_shape=fixed_image.shape)
    logger.debug("RotateTranslateWarpedImage returning transform=%s flip_ud=%s angle_deg=%s",
                 type(transform).__name__,
                 getattr(transform, 'flip_ud', None),
                 numpy.degrees(getattr(transform, 'angle', 0.0)))
    return normalize_rigid_transform_for_pyre_editing(transform)
    # pyre.state.currentStosConfig._transform_controller.SetPoints(transform.points)

    # pyre.history.SaveState(pyre.state.currentStosConfig._transform_controller.transform,
    # pyre.state.currentStosConfig._transform_controller.transform)


def create_pyre_grid_refinement_settings(
        source_img_data: nornir_imageregistration.ImagePermutationHelper,
        target_img_data: nornir_imageregistration.ImagePermutationHelper,
        *,
        num_iterations: int | None = None,
        grid_spacing: int | NDArray[np.integer] | Iterable[int] | None = None,
        cell_size: int | NDArray[np.integer] | Iterable[int] | None = None,
        angles_to_search: Iterable[float] | NDArray[np.floating] | None = None,
        estimate_angle: bool = False,
) -> GridRefinement:
    """Build STOS grid-refine settings that stay on host arrays.

    Pyre loads mosaics as NumPy for OpenGL. Forcing ``cupy_processing=False``
    keeps RefineTransform off CUDA so the job thread does not share the GPU
    with ``paintGL``. ``single_thread_processing`` stays False so images go to
    shared memory and per-cell work uses the CPU pool, matching buildmanager
    CPU refine. Buildmanager still uses the default ``UsingCupy()`` upload.
    """
    return GridRefinement.CreateWithPreprocessedImages(
        source_img_data=source_img_data,
        target_img_data=target_img_data,
        num_iterations=num_iterations,
        grid_spacing=grid_spacing,
        cell_size=cell_size,
        angles_to_search=angles_to_search,
        estimate_angle=estimate_angle,
        cupy_processing=False,
        single_thread_processing=False,
    )


def _as_stos_grid_transform(
        transform: ITransform,
        settings: GridRefinement,
        *,
        prefer_gpu: bool = False,
) -> ITransform:
    """Resample a refine result onto the STOS grid lattice (host arrays).

    ``RefineTransform`` works with irregular ``MeshWithRBFFallback`` control
    points between passes. ``RefineStosFile`` always converts the final mesh to
    a grid before save; Pyre must do the same so the UI stays on
    ``TransformType.GRID`` rather than flipping to mesh.
    """
    if getattr(transform, 'type', None) == nornir_imageregistration.transforms.TransformType.GRID:
        host = snapshot_transform_for_preview(transform)
        if host is not None and getattr(
                host, 'type', None) == nornir_imageregistration.transforms.TransformType.GRID:
            return host

    source_image = settings.source_image
    if source_image is None:
        raise ValueError("GridRefinement.source_image is required to convert refine output to a grid")
    source_shape = np.asarray(source_image.shape[:2], dtype=np.int64)
    return nornir_imageregistration.transforms.converters.ConvertTransformToGridTransform(
        transform,
        source_image_shape=source_shape,
        cell_size=settings.cell_size,
        grid_spacing=settings.grid_spacing,
        prefer_gpu=prefer_gpu,
    )


def compute_grid_refine_transform(
        transform: ITransform,
        settings: GridRefinement,
        cancel_event: threading.Event | None = None,
        progress_callback=None,
        save_plots: bool = True,
        preview_pass_transforms: bool = False,
        gpu_preview_grid_convert: bool = False) -> ITransform:
    """Run grid refine for *transform* using *settings*; intended for background workers.

    Forwards *progress_callback* so ``RefineTransform`` can report pass progress.
    When *preview_pass_transforms* is True, each pass snapshot is converted to a
    host ``Grid`` (optionally via GPU) so Pyre can update the view. The final
    result is always converted. ``settings.num_iterations`` caps the pass count;
    trusted-mesh convergence may stop the refine earlier.
    """
    with settings:
        def _grid_preview_callback(current, total, status, preview=None, **kwargs):
            if progress_callback is None:
                return
            grid_preview = None
            if preview_pass_transforms and preview is not None:
                try:
                    grid_preview = _as_stos_grid_transform(
                        preview, settings, prefer_gpu=gpu_preview_grid_convert)
                except Exception:
                    logger.exception("Could not convert refine preview to a grid transform")
                    grid_preview = preview
            if grid_preview is None and not kwargs:
                progress_callback(current, total, status)
                return
            try:
                progress_callback(current, total, status, grid_preview, **kwargs)
            except TypeError:
                progress_callback(current, total, status)

        callback = _grid_preview_callback if progress_callback is not None else None
        result = nornir_imageregistration.RefineTransform(
            transform,
            settings=settings,
            SaveImages=False,
            SavePlots=save_plots,
            outputDir=tempfile.gettempdir(),
            cancel_event=cancel_event,
            progress_callback=callback,
        )
        # Convert on this worker thread: GUI paint must not use CuPy arrays
        # allocated here (cudaErrorIllegalAddress).
        host = snapshot_transform_for_preview(result)
        to_grid = host if host is not None else result
        return _as_stos_grid_transform(to_grid, settings)

def GridRefineTransform(settings: GridRefinement | None):
    """Refine the current STOS transform using grid refinement. Updates TransformController.TransformModel in place."""
    if settings is None:
        return
    config = pyre.state.get_current_stos_config()
    if config is None:
        return
    try:
        updatedTransform = compute_grid_refine_transform(
            snapshot_transform_for_preview(config.TransformController.TransformModel)
            or config.TransformController.TransformModel,
            settings)
        config.TransformController.TransformModel = updatedTransform
        # pyre.history.SaveState(pyre.state.currentStosConfig._transform_controller.SetPoints,
    #                               pyre.state.currentStosConfig._transform_controller.points)
    except Exception as e:
        logger.exception("Exception running grid refinement")
        raise


@inject
def LinearBlendTransform(blend_factor: float,
                         command_history: ICommandHistory = Provide[IContainer.command_history]):
    """Blend the current control-point transform toward linear by blend_factor; saves state for undo."""
    config = pyre.state.get_current_stos_config()
    if config is None:
        return
    if not isinstance(config.Transform, IControlPoints):
        logger.warning("Linear blend requires control point based transform")
        return

    command_history.SaveState(config.TransformController.__setattr__,
                              'TransformModel',
                              config.TransformController.TransformModel)

    updated_transform = transform_utils.BlendWithLinear(
        config.Transform,
        blend_factor, ignore_rotation=False)

    config.TransformController.TransformModel = updated_transform
    logger.info("Linear blend completed for blend value %s", blend_factor)


def either_roi_is_masked(transform: ITransform,
                         target_mask: NDArray | None,
                         source_mask: NDArray | None,
                         target_controlpoint: PointLike,
                         alignmentArea: AreaLike,
                         source_controlpoint: PointLike | None = None,
                         min_unmasked: float = MASKED_RELAX_MIN_UNMASKED_DEFAULT,
                         ):
    """Return True when the alignment window has too little unmasked tissue.

    Crops axis-aligned windows at the control-point coordinates (the same size
    AttemptAlignPoint extracts). Does not warp through mesh/RBF: that path
    costs seconds per point and can hit GPU RBF on mosaic-edge cells.
    """
    del transform
    from nornir_imageregistration.grid_subdivision import cell_unmasked_fractions

    area = numpy.asarray(alignmentArea, dtype=numpy.int64).reshape(-1)
    if area.size < 2 or int(area[0]) <= 0 or int(area[1]) <= 0:
        return False
    cell = (int(area[0]), int(area[1]))
    threshold = float(min_unmasked)
    if target_mask is not None:
        target_yx = numpy.asarray(target_controlpoint, dtype=numpy.float64).reshape(1, 2)
        if float(cell_unmasked_fractions(target_mask, target_yx, cell)[0]) < threshold:
            return True
    if source_mask is not None and source_controlpoint is not None:
        source_yx = numpy.asarray(source_controlpoint, dtype=numpy.float64).reshape(1, 2)
        if float(cell_unmasked_fractions(source_mask, source_yx, cell)[0]) < threshold:
            return True
    return False


def StartAttemptAlignPoint(pool: nornir_pools.poolbase,  # type: ignore[type-arg]
                           task_description: str,
                           transform: ITransform,
                           target_image: NDArray,
                           source_image: NDArray,
                           target_mask: NDArray | None,
                           source_mask: NDArray | None,
                           target_image_stats: ImageStats,
                           source_image_stats: ImageStats,
                           target_controlpoint,
                           alignmentArea: NDArray | tuple[float, float],
                           anglesToSearch: Iterable[float],
                           estimate_angle: bool = False):
    """Start an async alignment attempt for one control point. Returns None if ROI is masked; otherwise returns the task."""
    from pyre.controllers import masked_grid_relax

    source_controlpoint = None
    if source_mask is not None:
        try:
            source_controlpoint = transform.InverseTransform(target_controlpoint)
        except Exception:
            source_controlpoint = None
    if either_roi_is_masked(
            transform,
            target_mask,
            source_mask,
            target_controlpoint,
            alignmentArea,
            source_controlpoint=source_controlpoint,
            min_unmasked=masked_grid_relax.resolve_min_unmasked()):
        return None

    if pool is None:
        if nornir_imageregistration.in_debug_mode():
            pool = nornir_pools.GetGlobalSerialPool()
        else:
            pool = nornir_pools.GetGlobalLocalMachinePool()

    task = nornir_imageregistration.local_distortion_correction.StartAttemptAlignPoint(pool,  # type: ignore[arg-type]
                                                                                       task_description,
                                                                                       transform=transform,
                                                                                       targetImage=target_image,
                                                                                       sourceImage=source_image,
                                                                                       target_image_stats=target_image_stats,
                                                                                       source_image_stats=source_image_stats,
                                                                                       target_controlpoint=target_controlpoint,
                                                                                       alignmentArea=alignmentArea,
                                                                                       anglesToSearch=anglesToSearch,
                                                                                       estimate_angle=estimate_angle,
                                                                                       search_scale=False)

    return task


def FindIndiciesOutsideImage(points: NDArray, image: NDArray):
    '''
    :param ndarray points: A nx2 array of coordinates in the image
    :param ndarray image: A nxm image
    :return: An nx1 array of bits, where 1 indicates the point was outside the image boundaries
    '''
    dims = image.shape
    outside = numpy.greater_equal(points, image.shape)
    too_large = numpy.any(outside, axis=1)

    outside_small = numpy.less(points, numpy.asarray([0, 0], dtype=numpy.int32))
    too_small = numpy.any(outside_small, axis=1)

    return numpy.maximum(too_large, too_small)


def _indices_to_remove_for_mask(
        points: NDArray,
        mask_image: NDArray) -> NDArray:
    """Return point indices that fall outside the mask image or on masked (zero) pixels."""
    xp = cp.get_array_module(points)
    point_indices = nornir_imageregistration.EnsureNumpyArray(
        xp.floor(points), dtype=np.int32)
    host_points = nornir_imageregistration.EnsureNumpyArray(points)
    num_points = host_points.shape[0]

    out_of_bounds = FindIndiciesOutsideImage(point_indices, mask_image)
    index_range = np.asarray(range(0, len(out_of_bounds)), dtype=np.int32)
    out_of_bounds_indices = index_range[out_of_bounds]

    points_and_index = np.hstack(
        (host_points, np.asarray(range(0, num_points), dtype=np.int32).reshape(num_points, 1))).astype(
        np.int32, copy=False)
    in_bounds_points_and_index = points_and_index[out_of_bounds == 0, :]

    points_in_mask = mask_image[in_bounds_points_and_index[:, 0], in_bounds_points_and_index[:, 1]]
    masked_point_indices = in_bounds_points_and_index[points_in_mask == 0, 2]

    all_masked_indices = np.concatenate((out_of_bounds_indices, masked_point_indices))
    all_masked_indices.sort()
    return all_masked_indices


def ClearPointsOnMask(controller: TransformController, SourceMaskImage: NDArray | None,
                      TargetMaskImage: NDArray | None):
    '''Remove all control points that fall on masked pixels or outside their image's mask.

    StosState keeps the source mask as ``FixedImageMaskViewModel`` and the target mask as
    ``WarpedImageMaskViewModel``; each mask is tested against the points of its own space.'''

    if SourceMaskImage is not None:
        source_points = controller.TransformModel.SourcePoints  # type: ignore[attr-defined]
        controller.RemovePoints(_indices_to_remove_for_mask(source_points, SourceMaskImage))

    if TargetMaskImage is not None:
        target_points = controller.TransformModel.TargetPoints  # type: ignore[attr-defined]
        controller.RemovePoints(_indices_to_remove_for_mask(target_points, TargetMaskImage))
