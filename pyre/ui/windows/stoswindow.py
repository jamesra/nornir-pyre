import os
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol, cast

import numpy as np

from dependency_injector.wiring import Provide, inject
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QMenu, QMenuBar
from PyQt6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PyQt6.QtCore import Qt, QUrl

from nornir_shared import prettyoutput
import nornir_imageregistration
from nornir_imageregistration.settings import SliceToSliceMethod
import nornir_imageregistration.transforms
from nornir_imageregistration.refine_shared.progress import snapshot_transform_for_preview
import nornir_pools as pools
import pyre
from pyre.common import (
    SaveRegisteredWarpedImage,
    warped_image_export,
    warped_image_export_bpp,
    build_stos_object_for_save,
    compute_grid_refine_transform,
    create_pyre_grid_refinement_settings,
    reset_stos_window_cameras,
    save_stos_object,
    stos_image_dims_from_stos_config,
)
from pyre.image_contrast import (
    contrast_for_loaded_image,
    contrast_for_loaded_pair,
    contrast_for_space,
)
from pyre.qt_eventmanager import qt_post_to_main
from pyre.registration_job import get_registration_job_runner
from pyre.settings import AppSettings, StosSettings, ImageAndMaskPath
from pyre.array_host import leading_axis_len
from pyre.space import Space
from pyre.container import IContainer
from pyre.interfaces.managers import ICommandHistory, IImageManager, IImageViewModelManager, IImageLoader
from pyre.interfaces.managers.window_manager import IWindowManager
import pyre.state
from pyre.interfaces.viewtype import ViewType
from pyre.interfaces.named_tuples import LoadStosResult
import pyre.ui
from pyre.ui.widgets import ImageTransformViewPanel
from pyre.ui.windows.filedrop import FileDrop
from pyre.ui.windows.help_dialog import ControlsHelpDialog
from pyre.ui.windows.refine_grid_settings_dialog import (
    GridSettingsDialogResult,
    RefineGridSettingsDialog,
)
from pyre.ui.window_geometry import (
    apply_frame_geometry_to_widget,
    apply_saved_browser_geometry,
    browser_visible_last_session,
)
from pyre.ui.windows.pyrewindows import PyreWindowBase
from pyre.stos_container import StosContainer
from pyre.stos_manual_paths import stos_volume_mismatch
from pyre.stos_registration import load_stos_transform
from pyre.observable import ObservableSet

logger = logging.getLogger(__name__)

_stos_save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyre-stos-save")
_warped_save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyre-warped-save")
_DEFAULT_BROWSER_LAYOUT_WIDTH = 350

# Help → Online Manual; the same link heads the bundled help text (pyre/README.txt).
PYRE_MANUAL_URL = "https://connectomes.pitt.edu/how-to/correct-a-registration-in-pyre.html"

_STOS_WINDOW_BASE_TITLES: dict[ViewType, str] = {
    ViewType.Source: "Source Image",
    ViewType.Target: "Target Image",
    # Carries the running build tag so it is obvious whether this window is showing a
    # freshly restarted Pyre or a stale process from before a source-code edit.
    ViewType.Composite: f"Composite Image [{pyre.build_tag()}]",
}


def format_stos_window_title(base: str, path: str | None) -> str:
    """Return ``base`` or ``base — <basename>`` when ``path`` is known."""
    if path is None or path == "":
        return base
    return f"{base} — {os.path.basename(path)}"


def _with_new_image(current: ImageAndMaskPath | None, filename: str) -> ImageAndMaskPath:
    """Return ``current`` with its image replaced by ``filename``, keeping its mask (or None)."""
    mask_path = None if current is None else current.mask_fullpath
    return ImageAndMaskPath(image_fullpath=filename, mask_fullpath=mask_path)


class ConvertTransformTypeMenuHost(Protocol):
    """Object that owns Convert Transform Type QActions."""

    _action_convert_rigid: QAction
    _action_convert_grid: QAction
    _action_convert_mesh: QAction
    _action_convert_rbf: QAction


def convert_transform_type_actions(
        window: ConvertTransformTypeMenuHost,
) -> dict[nornir_imageregistration.transforms.TransformType, QAction]:
    """Map Convert Transform Type menu items to transform types."""
    return {
        nornir_imageregistration.transforms.TransformType.RIGID: window._action_convert_rigid,
        nornir_imageregistration.transforms.TransformType.GRID: window._action_convert_grid,
        nornir_imageregistration.transforms.TransformType.MESH: window._action_convert_mesh,
        nornir_imageregistration.transforms.TransformType.RBF: window._action_convert_rbf,
    }


def sync_convert_transform_type_menu(
        window: ConvertTransformTypeMenuHost,
        current: nornir_imageregistration.transforms.TransformType,
) -> None:
    """Check the Convert Transform Type item matching ``current``."""
    matching = convert_transform_type_actions(window).get(current)
    if matching is not None:
        matching.setChecked(True)


class StosWindow(PyreWindowBase):
    stosfilename = ''
    stosdirname = ''
    imagedirname = ''
    imagepanel: ImageTransformViewPanel
    _space: Space
    dirname: str = ''
    _view_type: ViewType
    _folder_browser: 'StosFileBrowserWindow | None' = None  # shared across all StosWindow instances
    # Whether the browser was on screen when exit began; quitting hides it before aboutToQuit.
    _folder_browser_visible_at_exit: bool | None = None
    _stos_save_in_progress: bool = False
    _stos_save_initiator: 'StosWindow | None' = None
    _save_stos_menu_actions: list[QAction] = []
    # Status text while the Stos Directory loads a pair in the background; None when idle.
    # Save STOS stays disabled meanwhile: the panels and paths still belong to the old pair.
    _browser_load_message: str | None = None
    _warped_save_in_progress: bool = False
    _warped_save_initiator: 'StosWindow | None' = None
    _save_warped_menu_actions: list[QAction] = []
    _selected_points: ObservableSet[int] = Provide[StosContainer.selected_points]
    _transform_controller: pyre.state.TransformController
    _imageviewmodel_manager: IImageViewModelManager = Provide[IContainer.image_viewmodel_manager]
    _history_manager: ICommandHistory = Provide[IContainer.history_manager]
    _config = Provide[IContainer.config]
    _settings: AppSettings = Provide[IContainer.settings]
    _image_manager: IImageManager = Provide[IContainer.image_manager]
    _menu_workarounds: QMenu
    _action_reverse_angle: QAction
    _action_refine_rigid: QAction
    _action_refine_rigid_angle_search: QAction
    _action_estimate_scale: QAction
    _action_refine_grid: QAction
    _action_rotate_log_polar: QAction
    _action_rotate_brute: QAction
    _action_convert_rigid: QAction
    _action_convert_grid: QAction
    _action_convert_mesh: QAction
    _action_convert_rbf: QAction
    _convert_transform_type_group: QActionGroup
    _registration_actions: list[QAction]
    _action_cancel_registration: QAction

    @property
    def transform_controller(self) -> pyre.state.TransformController:
        return self._transform_controller

    @property
    def space(self) -> Space:
        """Which space images will be rendered in"""
        return self._space

    @property
    def showFixed(self) -> bool:
        return self.space == Space.Source

    @property
    def Composite(self) -> bool:
        return self._view_type == ViewType.Composite

    def lookatfixedpoint(self, point, scale):
        self.imagepanel.lookatfixedpoint(point, scale)

    @classmethod
    def update_window_titles(
            cls,
            settings: AppSettings,
            window_manager: IWindowManager) -> None:
        """Refresh Source/Target/Composite titles from known STOS and image paths."""
        stos = settings.stos
        source_path = (
            None if stos.source_image is None else stos.source_image.image_fullpath)
        target_path = (
            None if stos.target_image is None else stos.target_image.image_fullpath)
        titles = {
            ViewType.Source: format_stos_window_title(
                _STOS_WINDOW_BASE_TITLES[ViewType.Source], source_path),
            ViewType.Target: format_stos_window_title(
                _STOS_WINDOW_BASE_TITLES[ViewType.Target], target_path),
            ViewType.Composite: format_stos_window_title(
                _STOS_WINDOW_BASE_TITLES[ViewType.Composite], stos.stos_filename),
        }
        for view_type, title in titles.items():
            if view_type in window_manager:
                window_manager[view_type].setWindowTitle(title)

    @inject
    def __init__(self, parent,
                 window_id: ViewType,
                 title: str,
                 view_type: ViewType,
                 transform_controller: pyre.state.TransformController = Provide[IContainer.transform_controller]):

        super(StosWindow, self).__init__(parent=parent, windowID=window_id, title=title)

        self._transform_controller = transform_controller
        self._space = Space.Source if view_type in (ViewType.Source, ViewType.Composite) else Space.Target
        self._view_type = view_type

        self.FixedImageFullPath = None
        self.WarpedImageFullPath = None

        display_image_names = set([ViewType.Source.value, ViewType.Target.value]) if view_type == ViewType.Composite \
            else set([view_type.value])

        imagename_space_mapping = {}
        if view_type == ViewType.Composite:
            imagename_space_mapping[ViewType.Source.value] = Space.Source
            imagename_space_mapping[ViewType.Target.value] = Space.Target
        elif view_type == ViewType.Source:
            imagename_space_mapping[ViewType.Source.value] = Space.Source
        elif view_type == ViewType.Target:
            imagename_space_mapping[ViewType.Target.value] = Space.Target
        else:
            raise NotImplementedError("Unknown ViewType")

        self.imagepanel = ImageTransformViewPanel(parent=self,
                                                  space=self._space,
                                                  view_type=view_type,
                                                  transform_controller=transform_controller,
                                                  imagename_space_mapping=imagename_space_mapping,
                                                  selected_points=self._selected_points)
        self.imagepanel.show_lines = self._settings.ui.show_mesh_lines

        # Set the image panel as the central widget
        self.setCentralWidget(self.imagepanel)

        # Create menu
        self.createMenu()
        self._transform_controller.AddOnModelReplacedEventListener(self._update_workarounds_menu_state)
        self._transform_controller.AddOnModelReplacedEventListener(self._update_refinement_menu_state)
        self._transform_controller.AddOnModelReplacedEventListener(
            self._sync_convert_transform_type_menu)
        self._update_workarounds_menu_state()
        self._update_refinement_menu_state()
        self._sync_convert_transform_type_menu()
        get_registration_job_runner().add_busy_changed_listener(self._on_registration_busy_changed)
        # The status-bar Cancel cancels point queues too (deduplicated across STOS windows).
        get_registration_job_runner().add_cancel_listener(
            self._transform_controller.cancel_point_registrations)

        # Add drag and drop support
        self.file_drop = FileDrop(self)

        # Show the window
        self.show()

    @classmethod
    def sync_window_visibility_menus(cls, window_manager: IWindowManager) -> None:
        """Update View menu window checkmarks to match each view's visibility."""
        try:
            source_visible = window_manager[ViewType.Source].isVisible()
            target_visible = window_manager[ViewType.Target].isVisible()
            composite_visible = window_manager[ViewType.Composite].isVisible()
        except KeyError:
            return
        for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
            win = window_manager[view_type]
            if not isinstance(win, StosWindow):
                continue
            win.menuShowFixedImage.setChecked(target_visible)  # type: ignore[union-attr]
            win.menuShowWarpedImage.setChecked(source_visible)  # type: ignore[union-attr]
            win.menuShowCompositeImage.setChecked(composite_visible)  # type: ignore[union-attr]

    def createMenu(self):
        """Create the menu bar: File, Transform, Registration, View, Help."""
        menuBar = QMenuBar(self)
        self.setMenuBar(menuBar)

        menuBar.addMenu(self.__createFileMenu())
        menuBar.addMenu(self.__createTransformMenu())
        menuBar.addMenu(self.__createRegistrationMenu())

        # Kept as an attribute: layout entries depend on the display count.
        self.windmenu = self.__createViewMenu()
        menuBar.addMenu(self.windmenu)

        menuBar.addMenu(self.__createHelpMenu())

    def __createViewMenu(self):
        """Create the View menu: window layouts, window visibility, orientation, contrast."""
        menu = QMenu("&View", self)

        from PyQt6.QtGui import QGuiApplication
        displayCount = len(QGuiApplication.screens())

        if displayCount == 1:
            pass
        elif displayCount == 2:
            submenuWindow1 = menu.addAction("Left 1 Window View")
            submenuWindow2 = menu.addAction("Right 1 Window View")
            menu.addSeparator()
            submenuWindow3 = menu.addAction("2 Window View")

            submenuWindow1.triggered.connect(self.onLeft1WindowView)  # type: ignore[union-attr]
            submenuWindow2.triggered.connect(self.onRight1WindowView)  # type: ignore[union-attr]
            submenuWindow3.triggered.connect(self.on2WindowView)  # type: ignore[union-attr]
            menu.addSeparator()

        elif displayCount >= 3:
            submenuWindow1 = menu.addAction("Left 1 Window View")
            submenuWindow2 = menu.addAction("Center 1 Window View")
            submenuWindow3 = menu.addAction("Right 1 Window View")
            menu.addSeparator()
            submenuWindow4 = menu.addAction("Left 2 Window View")
            submenuWindow5 = menu.addAction("Right 2 Window View")
            menu.addSeparator()
            submenuWindow6 = menu.addAction("3 Window View")

            submenuWindow1.triggered.connect(self.onLeft1WindowView)  # type: ignore[union-attr]
            submenuWindow2.triggered.connect(self.onCenter1WindowView)  # type: ignore[union-attr]
            submenuWindow3.triggered.connect(self.onRight1WindowView)  # type: ignore[union-attr]
            submenuWindow4.triggered.connect(self.on2WindowView)  # type: ignore[union-attr]
            submenuWindow5.triggered.connect(self.onRight2WindowView)  # type: ignore[union-attr]
            submenuWindow6.triggered.connect(self.on3WindowView)  # type: ignore[union-attr]
            menu.addSeparator()

        # Checkable items that show or hide each STOS window.
        self.menuShowWarpedImage = menu.addAction("&Source Window")
        self.menuShowWarpedImage.setCheckable(True)  # type: ignore[union-attr]
        self.menuShowWarpedImage.setChecked(True)  # type: ignore[union-attr]
        self.menuShowWarpedImage.triggered.connect(self.onShowSourceWindow)  # type: ignore[union-attr]

        self.menuShowFixedImage = menu.addAction("&Target Window")
        self.menuShowFixedImage.setCheckable(True)  # type: ignore[union-attr]
        self.menuShowFixedImage.setChecked(True)  # type: ignore[union-attr]
        self.menuShowFixedImage.triggered.connect(self.onShowTargetWindow)  # type: ignore[union-attr]

        self.menuShowCompositeImage = menu.addAction("&Composite Window")
        self.menuShowCompositeImage.setCheckable(True)  # type: ignore[union-attr]
        self.menuShowCompositeImage.setChecked(True)  # type: ignore[union-attr]
        self.menuShowCompositeImage.triggered.connect(self.onShowCompositeWindow)  # type: ignore[union-attr]

        menu.addSeparator()

        restoreSubmenu = menu.addMenu("&Restore Orientation")
        assert restoreSubmenu is not None
        menuRestoreCompositeOnly = restoreSubmenu.addAction("&Composite Only")
        menuRestoreCompositeOnly.triggered.connect(  # type: ignore[union-attr]
            self.onRestoreOrientationCompositeOnly)
        menuRestoreAllWindows = restoreSubmenu.addAction("&All Windows")
        menuRestoreAllWindows.triggered.connect(  # type: ignore[union-attr]
            self.onRestoreOrientationAllWindows)
        restoreSubmenu.addSeparator()
        menuRestoreCompositeNoBrowser = restoreSubmenu.addAction("Composite Only, &without Browser")
        menuRestoreCompositeNoBrowser.triggered.connect(  # type: ignore[union-attr]
            self.onRestoreOrientationCompositeOnlyNoBrowser)
        menuRestoreAllNoBrowser = restoreSubmenu.addAction("All Windows, wi&thout Browser")
        menuRestoreAllNoBrowser.triggered.connect(  # type: ignore[union-attr]
            self.onRestoreOrientationAllWindowsNoBrowser)

        menu.addSeparator()
        menuContrast = menu.addAction("C&ontrast…")
        menuContrast.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.onContrastAdjustment())

        return menu

    def __createTransformMenu(self):
        """Create the Transform menu: edits to the transform model itself."""
        menu = QMenu("&Transform", self)

        convertSubmenu = menu.addMenu("&Convert Transform Type")
        assert convertSubmenu is not None
        self._action_convert_rigid = convertSubmenu.addAction("&Rigid")
        assert self._action_convert_rigid is not None
        self._action_convert_grid = convertSubmenu.addAction("&Grid")
        assert self._action_convert_grid is not None
        self._action_convert_mesh = convertSubmenu.addAction("&Mesh")
        assert self._action_convert_mesh is not None
        self._action_convert_rbf = convertSubmenu.addAction("R&BF")
        assert self._action_convert_rbf is not None
        self._convert_transform_type_group = QActionGroup(self)
        self._convert_transform_type_group.setExclusive(True)
        for action in (
                self._action_convert_rigid,
                self._action_convert_grid,
                self._action_convert_mesh,
                self._action_convert_rbf):
            action.setCheckable(True)
            self._convert_transform_type_group.addAction(action)
        self._action_convert_rigid.triggered.connect(self.onConvertToRigid)  # type: ignore[union-attr]
        self._action_convert_grid.triggered.connect(self.onConvertToGrid)  # type: ignore[union-attr]
        self._action_convert_mesh.triggered.connect(self.onConvertToMesh)  # type: ignore[union-attr]
        self._action_convert_rbf.triggered.connect(self.onConvertToRbf)  # type: ignore[union-attr]
        convertSubmenu.aboutToShow.connect(self._sync_convert_transform_type_menu)  # type: ignore[union-attr]

        # "\t" text is the shortcut column only: the view panels handle F themselves.
        menuFlip = menu.addAction("&Flip Source Image\tF")
        menuFlip.triggered.connect(self.onFlipImage)  # type: ignore[union-attr]

        menuReset = menu.addAction("&Reset Transform…")
        menuReset.triggered.connect(self.onResetTransformConfirmed)  # type: ignore[union-attr]

        menu.addSeparator()

        # Obscure migration aids; keep at the bottom of Transform.
        self._menu_workarounds = menu.addMenu("&Workarounds")
        assert self._menu_workarounds is not None
        self._action_reverse_angle = self._menu_workarounds.addAction("&Reverse Angle")
        self._action_reverse_angle.triggered.connect(self.onReverseAngle)  # type: ignore[union-attr]

        return menu

    def __createRegistrationMenu(self):
        """Create the Registration menu: automatic alignment jobs, cancel, and their settings."""
        menu = QMenu("&Registration", self)

        rotateTranslateSubmenu = menu.addMenu("&Estimate Rotation and Translation")
        assert rotateTranslateSubmenu is not None
        self._action_rotate_log_polar = rotateTranslateSubmenu.addAction("&Log Polar (Fast)")
        assert self._action_rotate_log_polar is not None
        self._action_rotate_log_polar.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.onRotateTranslate(SliceToSliceMethod.LogPolar))
        self._action_rotate_brute = rotateTranslateSubmenu.addAction("&Brute Force (Slow)")
        assert self._action_rotate_brute is not None
        self._action_rotate_brute.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.onRotateTranslate(SliceToSliceMethod.BruteForce))

        menu.addSeparator()

        # Rigid-only refines are hidden for other transform types
        # (_update_refinement_menu_state). Space / Shift+Space run them from a view.
        self._action_refine_rigid = menu.addAction("Refine Translation and &Scale\tSpace")
        assert self._action_refine_rigid is not None
        self._action_refine_rigid.triggered.connect(  # type: ignore[union-attr]
            self.onRefineRigid)
        self._action_refine_rigid_angle_search = menu.addAction(
            "Refine &Angle (±7.5°), Translation and Scale\tShift+Space")
        assert self._action_refine_rigid_angle_search is not None
        self._action_refine_rigid_angle_search.triggered.connect(  # type: ignore[union-attr]
            self.onRefineRigidAngleSearch)
        self._action_estimate_scale = menu.addAction("Estimate S&cale")
        assert self._action_estimate_scale is not None
        self._action_estimate_scale.triggered.connect(self.onEstimateScale)  # type: ignore[union-attr]
        self._action_refine_grid = menu.addAction("Refine w/ &Grid…")
        assert self._action_refine_grid is not None
        self._action_refine_grid.triggered.connect(self.onRefineGrid)  # type: ignore[union-attr]

        self._registration_actions = [
            self._action_rotate_log_polar,
            self._action_rotate_brute,
            self._action_refine_rigid,
            self._action_refine_rigid_angle_search,
            self._action_estimate_scale,
            self._action_refine_grid,
        ]

        menu.addSeparator()

        menuClearMasked = menu.addAction("Remove Points on &Masked Areas")
        menuClearMasked.triggered.connect(self.onClearMaskedPoints)  # type: ignore[union-attr]

        self._action_relax_exterior_grid = menu.addAction("Relax &Exterior Grid Points")
        assert self._action_relax_exterior_grid is not None
        self._action_relax_exterior_grid.triggered.connect(  # type: ignore[union-attr]
            self.onRelaxExteriorGridPoints)

        menu.addSeparator()

        # One cancel for every long-running task: queued control-point alignments
        # and the refine/rotate job. Escape is window-wide, except while a command
        # that uses Escape itself is active (see pyre.ui.escape_claim).
        self._action_cancel_registration = QAction("Cance&l Registration", self)
        self._action_cancel_registration.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        self._action_cancel_registration.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self._action_cancel_registration.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.cancel_all_long_running())
        self.addAction(self._action_cancel_registration)
        menu.addAction(self._action_cancel_registration)

        menu.addSeparator()

        menuROIInspector = menu.addAction("ROI &Inspector…")
        menuROIInspector.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.onShowROIInspector())

        menuTransforms = menu.addAction("&Transform Settings…")
        menuTransforms.triggered.connect(self.onTransformsSettings)  # type: ignore[union-attr]

        return menu

    def __createHelpMenu(self):
        """Create the Help menu."""
        menu = QMenu("&Help", self)

        menuInstructions = QAction("&Mouse and Keyboard Controls…", self)
        menuInstructions.setShortcut(QKeySequence(Qt.Key.Key_F1))
        menuInstructions.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        menuInstructions.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.onInstructions())
        menu.addAction(menuInstructions)

        menuWhatsNew = QAction("What's &New…", self)
        menuWhatsNew.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: self.onWhatsNew())
        menu.addAction(menuWhatsNew)

        menuManual = menu.addAction("&Online Manual")
        menuManual.triggered.connect(  # type: ignore[union-attr]
            lambda _checked=False: QDesktopServices.openUrl(QUrl(PYRE_MANUAL_URL)))

        return menu

    def __createFileMenu(self):
        """Create the File menu"""
        filemenu = QMenu("&File", self)

        menuOpenStos = filemenu.addAction("&Open STOS File…")
        menuOpenStos.setShortcut(QKeySequence(QKeySequence.StandardKey.Open))  # type: ignore[union-attr]
        menuOpenStos.triggered.connect(self.onOpenStos)  # type: ignore[union-attr]

        menuOpenStosBrowser = filemenu.addAction("Open STOS &Folder Browser…")
        menuOpenStosBrowser.triggered.connect(self.onOpenStosFolderBrowser)  # type: ignore[union-attr]

        filemenu.addSeparator()

        menuOpenSourceImage = filemenu.addAction("Open &Source Image…")
        menuOpenSourceImage.triggered.connect(self.onOpenSourceImage)  # type: ignore[union-attr]

        menuOpenTargetImage = filemenu.addAction("Open &Target Image…")
        menuOpenTargetImage.triggered.connect(self.onOpenTargetImage)  # type: ignore[union-attr]

        menuOpenSourceImageMask = filemenu.addAction("Open Source &Mask…")
        menuOpenSourceImageMask.triggered.connect(self.onOpenSourceImageMask)  # type: ignore[union-attr]

        menuOpenTargetImageMask = filemenu.addAction("Open Target Mas&k…")
        menuOpenTargetImageMask.triggered.connect(self.onOpenTargetImageMask)  # type: ignore[union-attr]

        filemenu.addSeparator()

        # Save always asks for the path, hence the ellipsis.
        menuSaveStos = filemenu.addAction("S&ave STOS File…")
        menuSaveStos.setShortcut(QKeySequence(QKeySequence.StandardKey.Save))  # type: ignore[union-attr]
        menuSaveStos.triggered.connect(self.onSaveStos)  # type: ignore[union-attr]
        if menuSaveStos not in StosWindow._save_stos_menu_actions:
            StosWindow._save_stos_menu_actions.append(menuSaveStos)

        # Review mode only (started from a review site's pyre://review link): send the registration back.
        menuSubmitReview = filemenu.addAction("Submit to &Review…")
        menuSubmitReview.triggered.connect(self.onSubmitToReview)  # type: ignore[union-attr]

        def _sync_review_action() -> None:
            from pyre.review_session import active_session
            menuSubmitReview.setVisible(active_session() is not None)  # type: ignore[union-attr]
        _sync_review_action()
        filemenu.aboutToShow.connect(_sync_review_action)  # type: ignore[union-attr]

        menuSaveWarpedImage = filemenu.addAction("Save &Warped Image…")
        menuSaveWarpedImage.triggered.connect(self.onSaveWarpedImage)  # type: ignore[union-attr]
        if menuSaveWarpedImage not in StosWindow._save_warped_menu_actions:
            StosWindow._save_warped_menu_actions.append(menuSaveWarpedImage)

        filemenu.addSeparator()

        menuExit = filemenu.addAction("E&xit")
        menuExit.triggered.connect(self.onExit)  # type: ignore[union-attr]

        return filemenu

    def onShowTargetWindow(self):
        """Handle Show Target Window action"""
        window = self._window_manager[ViewType.Target.value]
        window.setVisible(not window.isVisible())

    def onShowSourceWindow(self):
        """Handle Show Source Window action"""
        window = self._window_manager[ViewType.Source.value]
        window.setVisible(not window.isVisible())

    def onShowCompositeWindow(self):
        """Handle Show Composite Window action"""
        window = self._window_manager[ViewType.Composite.value]
        window.setVisible(not window.isVisible())

    def _set_layout_position(self, position, desired_displays: int = 1):
        """Position all rendering windows; on a 1-display layout, leave a left strip
        for the Stos Browser when it is already visible."""
        if desired_displays == 1:
            display_index = position if isinstance(position, int) else 0
            StosWindow.apply_single_monitor_all_windows_layout(
                self._window_manager, display_index)
            return
        super()._set_layout_position(position, desired_displays)
        self._layout_browser_left_of_composite()

    def _position_folder_browser_beside_composite(self) -> None:
        """Compatibility alias for docking the browser beside the composite window."""
        self._layout_browser_left_of_composite()

    @classmethod
    def _work_area_for_display(cls, display_index: int = 0) -> tuple[int, int, int, int]:
        """Return the work area (x, y, width, height) for display *display_index* (left-to-right)."""
        from PyQt6.QtGui import QGuiApplication

        screens = QGuiApplication.screens()
        if not screens:
            return 0, 0, 1920, 1080
        ordered = sorted(screens, key=lambda s: s.availableGeometry().x())
        index = max(0, min(int(display_index), len(ordered) - 1))
        geom = ordered[index].availableGeometry()
        return geom.x(), geom.y(), geom.width(), geom.height()

    @classmethod
    def _primary_work_area(cls) -> tuple[int, int, int, int]:
        """Return the leftmost screen work area (x, y, width, height)."""
        return cls._work_area_for_display(0)

    @classmethod
    def _browser_layout_width(cls) -> int:
        """Width reserved for the STOS file browser in automatic layouts."""
        browser = cls._folder_browser
        if browser is None:
            return _DEFAULT_BROWSER_LAYOUT_WIDTH
        min_width = browser.minimum_layout_width()
        return max(int(browser.width()), int(min_width))

    def _layout_browser_left_of_composite(self) -> None:
        """Dock the shared folder browser in the left strip of the primary work area."""
        StosWindow._layout_browser_in_work_area(self._window_manager)

    @classmethod
    def _layout_browser_in_work_area(
            cls,
            window_manager: IWindowManager | None = None,
            work_area: tuple[int, int, int, int] | None = None,
            with_browser: bool = True) -> int:
        """Place the open folder browser in the left strip; return the reserved width.

        Returns 0 when the browser is closed or minimized, so layouts give its strip to the
        other windows. No layout opens the browser. *with_browser* False minimizes an open
        browser so the views take the whole work area.
        """
        del window_manager
        browser = cls._folder_browser
        # Qt reports a minimized window as visible.
        if browser is None or not browser.isVisible() or browser.isMinimized():
            return 0
        if not with_browser:
            browser.showMinimized()
            return 0
        work_x, work_y, work_w, work_h = (
            work_area if work_area is not None else cls._primary_work_area())
        browser_w = min(cls._browser_layout_width(), max(work_w // 2, 1))
        apply_frame_geometry_to_widget(browser, work_x, work_y, browser_w, work_h)
        browser.raise_()
        return browser_w

    @classmethod
    def apply_single_monitor_composite_layout(cls, window_manager: IWindowManager,
                                              with_browser: bool = True) -> None:
        """Hide Source/Target; fill remaining work area with Composite (browser strip if open)."""
        if ViewType.Composite not in window_manager:
            return
        work_x, work_y, work_w, work_h = cls._primary_work_area()
        browser_w = cls._layout_browser_in_work_area(window_manager, with_browser=with_browser)

        if ViewType.Source in window_manager:
            window_manager[ViewType.Source].hide()
        if ViewType.Target in window_manager:
            window_manager[ViewType.Target].hide()
        composite = window_manager[ViewType.Composite]
        composite.show()
        apply_frame_geometry_to_widget(
            composite,
            work_x + browser_w,
            work_y,
            max(work_w - browser_w, 1),
            work_h,
        )
        cls.sync_window_visibility_menus(window_manager)

    @classmethod
    def apply_single_monitor_all_windows_layout(
            cls,
            window_manager: IWindowManager,
            display_index: int = 0,
            with_browser: bool = True) -> None:
        """Tile Source/Target on top and Composite below, leaving a left browser strip when open."""
        for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
            if view_type not in window_manager:
                return
        work_x, work_y, work_w, work_h = cls._work_area_for_display(display_index)
        browser_w = cls._layout_browser_in_work_area(
            window_manager, work_area=(work_x, work_y, work_w, work_h), with_browser=with_browser)

        rest_x = work_x + browser_w
        rest_w = max(work_w - browser_w, 1)
        half_x = rest_w // 2
        half_y = work_h // 2

        source = window_manager[ViewType.Source]
        target = window_manager[ViewType.Target]
        composite = window_manager[ViewType.Composite]
        source.show()
        target.show()
        composite.show()

        apply_frame_geometry_to_widget(source, rest_x, work_y, half_x, half_y)
        apply_frame_geometry_to_widget(target, rest_x + half_x, work_y, rest_w - half_x, half_y)
        apply_frame_geometry_to_widget(composite, rest_x, work_y + half_y, rest_w, work_h - half_y)
        cls.sync_window_visibility_menus(window_manager)

    def onRestoreOrientationCompositeOnly(self) -> None:
        """Restore a composite-only layout, with room for the STOS file browser when it is open."""
        StosWindow.apply_single_monitor_composite_layout(self._window_manager)

    def onRestoreOrientationAllWindows(self) -> None:
        """Restore Source/Target/Composite tiling, with room for the STOS file browser when it is open."""
        StosWindow.apply_single_monitor_all_windows_layout(self._window_manager)

    def onRestoreOrientationCompositeOnlyNoBrowser(self) -> None:
        """Composite-only layout over the whole work area; minimizes an open STOS file browser."""
        StosWindow.apply_single_monitor_composite_layout(self._window_manager, with_browser=False)

    def onRestoreOrientationAllWindowsNoBrowser(self) -> None:
        """Source/Target/Composite tiling over the whole work area; minimizes an open STOS file browser."""
        StosWindow.apply_single_monitor_all_windows_layout(self._window_manager, with_browser=False)

    def onRestoreOrientation(self) -> None:
        """Legacy entry point; defaults to All Windows restore."""
        self.onRestoreOrientationAllWindows()

    def onInstructions(self):
        """Open scrollable help scrolled to mouse and keyboard controls."""
        ControlsHelpDialog(self, self._config["readme"]).exec()

    def onWhatsNew(self) -> None:
        """Open the curated user changelog (Help → What's New)."""
        from pyre.ui.whats_new import show_whats_new
        show_whats_new(self, self._settings, full_history=True)

    def onTransformsSettings(self) -> None:
        """Open Registration → Transform Settings for registration defaults."""
        from pyre.ui.windows.transforms_settings_dialog import TransformsSettingsDialog
        TransformsSettingsDialog.edit_settings(self._settings, parent=self)
        self._sync_mesh_lines_from_settings()

    def _sync_mesh_lines_from_settings(self) -> None:
        """Push ``ui.show_mesh_lines`` to every visible STOS panel."""
        show = self._settings.ui.show_mesh_lines
        from pyre.ui.windows.stoswindow import StosWindow
        for vt in (ViewType.Composite, ViewType.Source, ViewType.Target):
            if vt not in self._window_manager:
                continue
            win = self._window_manager[vt]
            if isinstance(win, StosWindow) and win.isVisible():
                win.imagepanel.show_lines = show
                win.imagepanel._glpanel.update()

    def _auto_enable_mesh_lines(self) -> None:
        """Turn on mesh lines after a non-rigid transform is installed."""
        import nornir_imageregistration
        model = self._transform_controller.TransformModel
        if model is not None and not isinstance(model, nornir_imageregistration.IRigidTransform):
            self._settings.ui.show_mesh_lines = True
            self._sync_mesh_lines_from_settings()

    def onContrastAdjustment(self, space: Space | None = None) -> None:
        """Open the non-modal contrast window for Source or Target."""
        from pyre.ui.windows.contrast_adjustment_window import ContrastAdjustmentWindow
        if space is None:
            if self._view_type == ViewType.Target:
                space = Space.Target
            else:
                space = Space.Source
        ContrastAdjustmentWindow.show_for_space(
            space, parent=None, settings=self._settings)

    def onShowROIInspector(self) -> None:
        """Open (or raise) the registration ROI inspector tool window."""
        from pyre.ui.windows.registration_roi_inspector import RegistrationROIInspector
        inspector = RegistrationROIInspector.show_instance(parent=None)
        # Register per-TC callbacks the first time; reuse if already connected.
        tc = self._transform_controller
        if not hasattr(tc, '_roi_inspector_listener_installed'):
            def _on_alignment(point_id: int, record: object) -> None:
                inst = RegistrationROIInspector.instance()
                if inst is not None:
                    inst.update_from_record(point_id, record)

            def _on_applied(point_id: int, applied: bool, reason: str) -> None:
                inst = RegistrationROIInspector.instance()
                if inst is not None:
                    inst.update_apply_status(point_id, applied, reason)

            tc.AddAlignmentResultListener(_on_alignment)
            tc.AddAlignmentAppliedListener(_on_applied)
            tc._roi_inspector_listener_installed = True  # type: ignore[attr-defined]

    def onResetTransform(self):
        """Reset to an identity Rigid transform (zero offset, angle, and scale)."""
        if pyre.state.get_current_stos_config() is None:
            return
        model = self.transform_controller.TransformModel
        if isinstance(model, nornir_imageregistration.IRigidTransform):
            self.transform_controller.reset_rigid_transform()
        else:
            self.transform_controller.TransformModel = (
                pyre.controllers.transformcontroller.CreateDefaultRigidTransform())
        self.imagepanel._glpanel.update()

    def onResetTransformConfirmed(self) -> None:
        """Ask before Transform → Reset Transform discards every control point."""
        reply = QMessageBox.question(
            self,
            "Reset transform",
            "Replace the current transform with an identity rigid transform? "
            "All control points are discarded.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.onResetTransform()

    def onClearAllPoints(self):
        """Deprecated alias for onResetTransform."""
        self.onResetTransform()

    def onClearMaskedPoints(self):
        """Handle Clear Masked Points action"""
        config = pyre.state.get_current_stos_config()
        if config is None:
            return
        # StosState's Fixed* mask is the source-image mask and Warped* is the target-image mask.
        source_mask_vm = config.FixedImageMaskViewModel
        target_mask_vm = config.WarpedImageMaskViewModel
        if source_mask_vm is None and target_mask_vm is None:
            return
        pyre.common.ClearPointsOnMask(
            self._transform_controller,
            None if source_mask_vm is None else source_mask_vm.Image,
            None if target_mask_vm is None else target_mask_vm.Image)

    def onRelaxExteriorGridPoints(self) -> None:
        """Settle free/exterior grid TargetPoints with one masked-spring BFS step."""
        self._transform_controller.enqueue_relax_exterior_grid_points(
            undo_points=self._transform_controller.copy_points())

    def onFlipImage(self):
        """Handle Flip Image action"""
        self.transform_controller.FlipWarped()

    def onReverseAngle(self) -> None:
        """Negate rigid angle (workaround for flipped CS2D ITK angle on reload)."""
        self.transform_controller.negate_rigid_angle()
        self.imagepanel._glpanel.update()

    def _sync_convert_transform_type_menu(self, *args: object) -> None:
        """Check the Convert Transform Type item matching the current model."""
        sync_convert_transform_type_menu(self, self._transform_controller.type)

    def _update_workarounds_menu_state(self, *args: object) -> None:
        """Enable Workarounds items only when applicable; disable the submenu if empty."""
        is_rigid = isinstance(
            self._transform_controller.TransformModel,
            nornir_imageregistration.IRigidTransform)
        self._action_reverse_angle.setEnabled(is_rigid)
        any_enabled = any(action.isEnabled() for action in self._menu_workarounds.actions())
        menu_action = self._menu_workarounds.menuAction()
        if menu_action is not None:
            menu_action.setEnabled(any_enabled)

    def _update_refinement_menu_state(self, *args: object) -> None:
        """Show rigid-only Refinement items only when the current transform is rigid."""
        is_rigid = isinstance(
            self._transform_controller.TransformModel,
            nornir_imageregistration.IRigidTransform)
        is_grid = isinstance(
            self._transform_controller.TransformModel,
            nornir_imageregistration.IGridTransform)
        self._action_refine_rigid.setVisible(is_rigid)
        self._action_refine_rigid_angle_search.setVisible(is_rigid)
        self._action_estimate_scale.setVisible(is_rigid)
        self._action_relax_exterior_grid.setEnabled(is_grid)

    def cancel_all_long_running(self) -> None:
        """Cancel queued control-point alignments and the running refine/rotate job.

        Pool workers already aligning a point are not killed (the pool is
        shared); their results are discarded. Points already moved stay moved.
        """
        self._transform_controller.cancel_point_registrations()
        get_registration_job_runner().request_cancel()

    def _on_registration_busy_changed(self, busy: bool) -> None:
        """Enable/disable long registration menu actions while a job runs."""
        for action in getattr(self, "_registration_actions", []):
            action.setEnabled(not busy)
        if not busy:
            self._update_refinement_menu_state()

    def _submit_registration_job(
            self,
            *,
            title: str,
            worker,
            on_success,
            error_title: str,
            on_preview=None,
    ) -> None:
        """Submit a background registration job or warn if one is already running."""
        runner = get_registration_job_runner()
        if runner.busy:
            QMessageBox.information(
                self,
                title,
                "Another registration job is already running. Cancel it or wait for it to finish.",
            )
            return

        def _on_error(exc: BaseException) -> None:
            logger.exception("%s failed", title)
            QMessageBox.warning(self, error_title, str(exc))

        def _on_cancelled() -> None:
            logger.info("%s cancelled", title)

        started = runner.submit(
            worker,
            title=title,
            on_success=on_success,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
            on_preview=on_preview,
        )
        if not started:
            QMessageBox.information(
                self,
                title,
                "Another registration job is already running. Cancel it or wait for it to finish.",
            )

    def onRefineRigid(self) -> None:
        """BruteForce refine of translation and scale at the current angle."""
        self.start_rigid_refine_job(search_angle=False)

    def onRefineRigidAngleSearch(self) -> None:
        """BruteForce refine of angle (±7.5°), translation and scale."""
        self.start_rigid_refine_job(search_angle=True)

    def onEstimateScale(self) -> None:
        """Measure the scale between the images and set it on the rigid transform; Ctrl+Z undoes it.

        Only the scale changes: the angle, flip and the rotation pivot's place on the target stay.
        """
        current_transform = self._transform_controller.TransformModel
        if not isinstance(current_transform, nornir_imageregistration.IRigidTransform):
            QMessageBox.warning(self, "Estimate Scale", "Estimate Scale requires a rigid transform.")
            return

        def _worker(cancel_event, progress_callback):
            return pyre.common.EstimateRigidScale(
                current_transform=current_transform,
                source_image_key=Space.Source,  # type: ignore[arg-type]
                target_image_key=Space.Target,  # type: ignore[arg-type]
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )

        def _on_success(scale: float | None) -> None:
            model = self._transform_controller.TransformModel
            if scale is None or model is not current_transform:
                return  # images missing, or the transform was replaced while the job ran
            from pyre.commands.transform_undo import save_rigid_undo
            state_before = model.GetRigidState()  # type: ignore[union-attr]
            pyre.common.apply_rigid_scale(model, scale)
            save_rigid_undo(self._history_manager, self._transform_controller, state_before)
            logger.info("Estimate Scale: %.5f -> %.5f", float(state_before.get("scalar", 1.0)), scale)
            from pyre.common import repaint_peer_stos_gl_panels
            repaint_peer_stos_gl_panels(self._window_manager)

        self._submit_registration_job(
            title="Estimate scale",
            worker=_worker,
            on_success=_on_success,
            error_title="Estimate Scale",
        )

    def start_rigid_refine_job(self, search_angle: bool) -> None:
        """Run rigid refine as a cancellable background job; install the result on success."""
        current_transform = self._transform_controller.TransformModel
        if not isinstance(current_transform, nornir_imageregistration.IRigidTransform):
            QMessageBox.warning(
                self,
                "Refine rigid transform",
                "Rigid refinement requires a rigid transform.",
            )
            return

        title = "Refine angle, translation and scale" if search_angle else "Refine translation and scale"

        def _worker(cancel_event, progress_callback):
            return pyre.common.RefineRigidTransformLocal(
                current_transform=current_transform,
                search_angle=search_angle,
                source_image_key=Space.Source,  # type: ignore[arg-type]
                target_image_key=Space.Target,  # type: ignore[arg-type]
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )

        def _on_success(resulting_transform) -> None:
            if resulting_transform is not None:
                self._transform_controller.apply_external_transform(resulting_transform)
                from pyre.common import repaint_peer_stos_gl_panels
                repaint_peer_stos_gl_panels(self._window_manager)
                self._auto_enable_mesh_lines()

        self._submit_registration_job(
            title=title,
            worker=_worker,
            on_success=_on_success,
            error_title="Refine rigid transform",
        )

    def onRotateTranslate(self, method: SliceToSliceMethod = SliceToSliceMethod.LogPolar):
        """Run rotate-translate estimate using the selected registration method."""
        logger.debug("Rotate translate estimate triggered method=%s", method.name)
        settings = self._settings.stos.brute_registration
        limit_image_size = True
        if method == SliceToSliceMethod.BruteForce:
            # Brute Force asks how much to search (angles, scales, flip, image size) and keeps the
            # answer for the next run (James, 2026-11-20).
            from pyre.ui.windows.brute_search_dialog import BruteSearchDialog
            chosen = BruteSearchDialog.ask(self._settings, self)
            if chosen is None:
                return
            settings = chosen
            limit_image_size = False
        title = (
            "Brute-force rotate/translate"
            if method == SliceToSliceMethod.BruteForce
            else "Log-polar rotate/translate"
        )

        def _worker(cancel_event, progress_callback):
            return pyre.common.RotateTranslateWarpedImage(
                source_image_key=Space.Source,  # type: ignore[arg-type]
                target_image_key=Space.Target,  # type: ignore[arg-type]
                settings=settings,
                LimitImageSize=limit_image_size,
                method=method,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )

        def _on_success(resulting_transform) -> None:
            logger.debug(
                "Rotate translate estimate result_is_none=%s method=%s",
                resulting_transform is None,
                method.name,
            )
            if resulting_transform is not None:
                self._transform_controller.apply_external_transform(resulting_transform)
                from pyre.common import repaint_peer_stos_gl_panels
                repaint_peer_stos_gl_panels(self._window_manager)
                self._auto_enable_mesh_lines()

        self._submit_registration_job(
            title=title,
            worker=_worker,
            on_success=_on_success,
            error_title="Rotate translate estimate",
        )

    def start_grid_refine_job(
            self,
            user_settings: GridSettingsDialogResult,
            *,
            title: str,
            save_plots: bool = True,
    ) -> None:
        """Submit one CPU RefineTransform job using *user_settings* from the dialog.

        ``num_iterations`` is the maximum pass count of a single refine, not a
        loop of one-pass Shift+Space jobs. Locks, trusted tiers, ring pose, and
        cell-size adaptation only persist inside that call.
        Pass previews (``report_pass_transform`` → grid convert → UI) are off
        unless ``grid_refine.preview_pass_transforms`` is enabled.
        """
        from pyre.image_contrast import contrasted_permutation_helper
        source_for_refine = contrasted_permutation_helper(
            self._image_manager[ViewType.Source],
            contrast_for_space(Space.Source, settings=self._settings),
        )
        target_for_refine = contrasted_permutation_helper(
            self._image_manager[ViewType.Target],
            contrast_for_space(Space.Target, settings=self._settings),
        )
        # Host mesh so the worker never shares CuPy control points with paintGL.
        # Always taken from the live TransformController model (manual rigid edits
        # included) — never reloaded from the .stos path on disk.
        transform_snapshot = snapshot_transform_for_preview(
            self._transform_controller.TransformModel)
        if transform_snapshot is None:
            logger.warning("%s: could not snapshot the live transform", title)
            return
        live = self._transform_controller.TransformModel
        if isinstance(live, nornir_imageregistration.IRigidTransform):
            offset = np.asarray(getattr(live, "target_offset", (0.0, 0.0)), dtype=np.float64).ravel()[:2]
            snap_offset = np.asarray(
                getattr(transform_snapshot, "target_offset", (0.0, 0.0)), dtype=np.float64).ravel()[:2]
            logger.info(
                "%s input transform=%s angle_deg=%.3f offset_yx=(%.2f, %.2f) "
                "snapshot_offset_yx=(%.2f, %.2f) (live model, not .stos reload)",
                title,
                type(live).__name__,
                float(np.degrees(float(getattr(live, "angle", 0.0) or 0.0))),
                float(offset[0]), float(offset[1]),
                float(snap_offset[0]), float(snap_offset[1]),
            )
        else:
            n_pts = leading_axis_len(getattr(live, "points", None))
            logger.info(
                "%s input transform=%s points=%s (live model, not .stos reload)",
                title,
                type(live).__name__,
                n_pts,
            )
        user_iterations = user_settings.num_iterations
        user_grid_spacing = user_settings.grid_spacing
        user_cell_size = user_settings.cell_size
        user_angle_range = user_settings.angle_range
        user_estimate_angle = bool(user_settings.estimate_angle)
        grid_defaults = self._settings.stos.grid_refine
        preview_passes = bool(grid_defaults.preview_pass_transforms)
        gpu_preview_convert = bool(grid_defaults.gpu_preview_grid_convert)

        def _worker(cancel_event, progress_callback):
            settings = create_pyre_grid_refinement_settings(
                source_for_refine,
                target_for_refine,
                num_iterations=user_iterations,
                grid_spacing=user_grid_spacing,
                cell_size=user_cell_size,
                angles_to_search=user_angle_range,
                estimate_angle=user_estimate_angle,
            )
            return compute_grid_refine_transform(
                transform_snapshot,
                settings,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                save_plots=save_plots,
                preview_pass_transforms=preview_passes,
                gpu_preview_grid_convert=gpu_preview_convert,
            )

        def _apply_refine_transform(updated_transform, *, kind: str) -> None:
            if updated_transform is None:
                logger.warning("%s %s without a transform result", title, kind)
                return
            n_pts = getattr(updated_transform, "points", None)
            n = leading_axis_len(n_pts)
            logger.info(
                "%s applying %s type=%s points=%s",
                title,
                kind,
                type(updated_transform).__name__,
                n,
            )
            self._transform_controller.apply_external_transform(updated_transform)
            from pyre.common import repaint_peer_stos_gl_panels
            repaint_peer_stos_gl_panels(self._window_manager)
            self._auto_enable_mesh_lines()

        def _points_unchanged(updated_transform) -> bool:
            """True when refine handed back the same control points it was given."""
            before = getattr(transform_snapshot, "points", None)
            after = getattr(updated_transform, "points", None)
            if before is None or after is None:
                return False
            before = nornir_imageregistration.EnsureNumpyArray(before)
            after = nornir_imageregistration.EnsureNumpyArray(after)
            return before.shape == after.shape and bool(np.allclose(before, after))

        def _on_preview(updated_transform) -> None:
            _apply_refine_transform(updated_transform, kind="pass preview")

        def _on_success(updated_transform) -> None:
            _apply_refine_transform(updated_transform, kind="result")
            unchanged = _points_unchanged(updated_transform)
            if unchanged:
                msg = (f"{title}: no cells registered well enough; the prior transform "
                       f"was kept unchanged. See the log for rejection counts.")
                logger.warning(msg)
                sb = self.statusBar()
                if sb is not None:
                    sb.showMessage(msg, 20000)

        self._submit_registration_job(
            title=title,
            worker=_worker,
            on_success=_on_success,
            error_title=title,
            on_preview=_on_preview if preview_passes else None,
        )

    def onRefineGrid(self):
        """Handle Refine Grid action"""
        if self._settings.stos.source_image is None or \
                self._settings.stos.target_image is None:
            print("Need both images loaded with a transform to run refine grid")
            return None

        user_settings = RefineGridSettingsDialog.GetGridRefineSettings(
            self, app_settings=self._settings)
        if user_settings is None:
            return None

        self.start_grid_refine_job(
            user_settings,
            title="Refine w/ Grid",
            save_plots=True,
        )

    def _convertTransformTo(self, transform_type: nornir_imageregistration.transforms.TransformType):
        """Convert the current transform model to the requested transform type."""
        current_transform = self._transform_controller.TransformModel
        if current_transform.type == transform_type:
            return

        kwargs = {}
        try:
            source_image = self._image_manager[ViewType.Source]
            kwargs["source_image_shape"] = source_image.shape
        except Exception:
            # Some conversion paths do not require an image shape.
            pass

        if transform_type == nornir_imageregistration.transforms.TransformType.GRID:
            from pyre.ui.windows.refine_grid_settings_dialog import (
                ConvertToGridDialog,
                GridDivisionMode,
            )
            grid_settings = ConvertToGridDialog.GetGridDivisionSettings(
                self, app_settings=self._settings)
            if grid_settings is None:
                return
            if grid_settings.mode == GridDivisionMode.SPACING:
                spacing_yx = (grid_settings.spacing_y, grid_settings.spacing_x)
                kwargs["grid_spacing"] = spacing_yx
                kwargs["cell_size"] = spacing_yx
            else:
                kwargs["grid_dims"] = (grid_settings.dims_rows, grid_settings.dims_cols)

        try:
            converted_transform = nornir_imageregistration.transforms.ConvertTransform(
                current_transform,
                transform_type,
                **kwargs
            )
            # Ctrl+Z restores the previous model object (same pattern as BlendLinear).
            self._history_manager.SaveState(
                self._transform_controller.__setattr__,
                "TransformModel",
                current_transform,
            )
            self._transform_controller.TransformModel = converted_transform
        except Exception as e:
            logger.exception("Failed converting transform to %s", transform_type.value)
            QMessageBox.warning(
                self,
                "Convert Transform Type",
                f"Unable to convert transform to {transform_type.value}: {e}"
            )

    def onConvertToRigid(self):
        """Convert the current transform to a rigid transform."""
        self._convertTransformTo(nornir_imageregistration.transforms.TransformType.RIGID)

    def onConvertToGrid(self):
        """Convert the current transform to a grid transform."""
        self._convertTransformTo(nornir_imageregistration.transforms.TransformType.GRID)

    def onConvertToMesh(self):
        """Convert the current transform to a mesh transform."""
        self._convertTransformTo(nornir_imageregistration.transforms.TransformType.MESH)

    def onConvertToRbf(self):
        """Convert the current transform to an RBF transform."""
        self._convertTransformTo(nornir_imageregistration.transforms.TransformType.RBF)

    def onOpenSourceImage(self):
        """Handle Open Source Image action."""
        dialog = QFileDialog(self)
        dialog.setWindowTitle("Choose a source (mapped) image")
        dialog.setDirectory(StosWindow.imagedirname)
        dialog.setNameFilter("All files (*.*)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                config = pyre.state.get_current_stos_config()
                if config is not None:
                    filename = selected_files[0]
                    StosWindow.imagedirname = os.path.dirname(filename)
                    config.LoadSourceImage(filename)
                    self._settings.stos.source_image = _with_new_image(
                        self._settings.stos.source_image, filename)
                    self._load_image_contrast(Space.Source, filename)
                    StosWindow.update_window_titles(self._settings, self._window_manager)

    onOpenFixedImage = onOpenSourceImage

    def onOpenTargetImage(self):
        """Handle Open Target Image action."""
        dialog = QFileDialog(self)
        dialog.setWindowTitle("Choose a target (control) image")
        dialog.setDirectory(StosWindow.imagedirname)
        dialog.setNameFilter("All files (*.*)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                config = pyre.state.get_current_stos_config()
                if config is not None:
                    filename = selected_files[0]
                    StosWindow.imagedirname = os.path.dirname(filename)
                    config.LoadTargetImage(filename)
                    self._settings.stos.target_image = _with_new_image(
                        self._settings.stos.target_image, filename)
                    self._load_image_contrast(Space.Target, filename)
                    StosWindow.update_window_titles(self._settings, self._window_manager)

    onOpenWarpedImage = onOpenTargetImage

    def _load_image_contrast(self, space: Space, path: str) -> None:
        """Show the contrast saved for the image just opened in *space* (identity or Auto when it has none)."""
        try:
            helper = self._image_manager[ViewType.Target if space == Space.Target else ViewType.Source]
            image = helper.Image
        except KeyError:
            image = None
        contrast_for_loaded_image(space, path, image, self._settings)

    def onOpenSourceImageMask(self):
        """Handle Open Source Image Mask action."""
        dialog = QFileDialog(self)
        dialog.setWindowTitle("Choose a mask for the source image")
        dialog.setDirectory(StosWindow.imagedirname)
        dialog.setNameFilter("All files (*.*)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                config = pyre.state.get_current_stos_config()
                if config is not None:
                    filename = selected_files[0]
                    StosWindow.imagedirname = os.path.dirname(filename)
                    config.FixedImageMaskViewModel = config.LoadFixedMaskImage(filename)

    onOpenFixedImageMask = onOpenSourceImageMask

    def onOpenTargetImageMask(self):
        """Handle Open Target Image Mask action."""
        dialog = QFileDialog(self)
        dialog.setWindowTitle("Choose a mask for the target image")
        dialog.setDirectory(StosWindow.imagedirname)
        dialog.setNameFilter("All files (*.*)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                config = pyre.state.get_current_stos_config()
                if config is not None:
                    filename = selected_files[0]
                    StosWindow.imagedirname = os.path.dirname(filename)
                    config.WarpedImageMaskViewModel = config.LoadWarpedMaskImage(filename)

    onOpenWarpedImageMask = onOpenTargetImageMask

    def onOpenStos(self):
        """Handle Open Stos File action"""
        config = pyre.state.get_current_stos_config()
        dirname = config.stosdirname if config is not None else ''
        dialog = QFileDialog(self)
        dialog.setWindowTitle("Choose a file")
        dialog.setDirectory(dirname)
        dialog.setNameFilter("Stos files (*.stos)")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected_files = dialog.selectedFiles()
            if selected_files:
                filename = selected_files[0]
                self.dirname = os.path.dirname(filename)
                StosWindow.stosfilename = os.path.basename(filename)
                self.loadStos(filename, browser_folder=None, browser_flat_manual=False)
                if StosWindow._folder_browser is not None:
                    StosWindow._folder_browser.set_current_file(filename)

    @classmethod
    def _ensure_folder_browser(cls) -> 'StosFileBrowserWindow':
        """Create the shared folder browser window if needed."""
        from pyre.ui.windows.stosfilebrowser import StosFileBrowserWindow
        if cls._folder_browser is None:
            cls._folder_browser = StosFileBrowserWindow(parent=None)
        return cls._folder_browser

    @classmethod
    def show_folder_browser(cls, anchor_window: 'StosWindow | None' = None,
                            settings: AppSettings | None = None) -> None:
        """Show the shared folder browser and optionally dock it beside the composite view."""
        browser = cls._ensure_folder_browser()
        browser.show()
        browser.raise_()
        browser.activateWindow()
        if settings is None and anchor_window is not None:
            settings = anchor_window._settings
        if settings is not None and apply_saved_browser_geometry(settings, browser, force_visible=True):
            return
        if anchor_window is not None:
            anchor_window._layout_browser_left_of_composite()

    @classmethod
    def open_folder_browser_if_cached_folder_exists(
            cls,
            settings: AppSettings,
            anchor_window: 'StosWindow',
            *,
            geometry_restored: bool = False,
    ) -> None:
        """Show the browser at startup when a saved folder path still exists.

        A browser that was closed when Pyre last quit stays closed (and is not created, so it
        does not scan the folder) until it is opened from the menu.
        """
        from PyQt6.QtGui import QGuiApplication
        from pyre.ui.windows.stosfilebrowser import StosFileBrowserWindow
        if not StosFileBrowserWindow.has_cached_folder(settings):
            return
        if not browser_visible_last_session(settings):
            if not geometry_restored and len(QGuiApplication.screens()) == 1:
                cls.apply_single_monitor_composite_layout(anchor_window._window_manager)
            return
        browser = cls._ensure_folder_browser()
        last_loaded = settings.stos.stos_fullpath
        if last_loaded:
            browser.set_current_file(last_loaded)
        browser.show()
        browser.raise_()
        restored_saved = apply_saved_browser_geometry(settings, browser, force_visible=True)
        if restored_saved:
            return
        display_count = len(QGuiApplication.screens())
        if not geometry_restored and display_count == 1:
            cls.apply_single_monitor_composite_layout(anchor_window._window_manager)
            return
        anchor_window._layout_browser_left_of_composite()

    def onOpenStosFolderBrowser(self):
        """Show (or create) the Stos Folder Browser window."""
        StosWindow.show_folder_browser(anchor_window=self)

    @classmethod
    def close_folder_browser(cls) -> None:
        """Close the shared Stos file browser window, if it is open."""
        browser = cls._folder_browser
        if browser is None:
            return
        browser.close()
        cls._folder_browser = None

    def onExit(self):
        """Exit the application; folder-browser geometry is captured on aboutToQuit.

        Qt closes every window while quitting, so the browser's visibility is recorded
        here (on the first call; closing the STOS windows re-enters onExit) for the next launch.
        """
        if StosWindow._folder_browser_visible_at_exit is None:
            browser = StosWindow._folder_browser
            StosWindow._folder_browser_visible_at_exit = browser is not None and browser.isVisible()
        super().onExit()

    @staticmethod
    @inject
    def load_stos_data(
            filename: str,
            image_loader: IImageLoader = Provide[IContainer.image_loader],
    ) -> LoadStosResult:
        """Decode STOS images off the UI path; does not create viewmodels or install transform."""
        return image_loader.load_stos_images(filename)  # type: ignore[attr-defined, no-any-return]

    @staticmethod
    @inject
    def apply_stos_load_result(
            filename: str,
            load_result: LoadStosResult,
            image_loader: IImageLoader = Provide[IContainer.image_loader],
            stos_transform_controller: pyre.state.TransformController = Provide[
                StosContainer.transform_controller],
            settings: AppSettings = Provide[IContainer.settings],
            window_manager: IWindowManager = Provide[IContainer.window_manager],
            browser_folder: str | None = None,
            browser_flat_manual: bool = False,
            browser_basename: str | None = None) -> LoadStosResult:
        """Commit a decoded STOS load on the main thread (managers, transform, titles)."""
        stos_transform_controller.cancel_in_flight_registrations()
        image_loader.commit_load_results_to_image_manager(load_result)  # type: ignore[attr-defined]
        image_loader.create_image_viewmodel(load_result=load_result.source)
        image_loader.create_image_viewmodel(load_result=load_result.target)
        # The previous pair's views were dropped by the slot change; free what this pair does not reuse.
        image_loader.release_unused_cache_entries(  # type: ignore[attr-defined]
            {load_result.source.filepath_cache_key, load_result.target.filepath_cache_key})

        settings.stos.stos_filename = filename
        settings.stos.stos_opened_from_browser_folder = browser_folder
        settings.stos.stos_browser_flat_manual = browser_flat_manual
        settings.stos.stos_browser_basename = browser_basename
        transform = load_stos_transform(
            load_result.stos.Transform,  # type: ignore[arg-type]
            settings.stos.open_mesh_transforms_as,
        )
        stos_transform_controller.mesh_display.open_stos(filename)
        stos_transform_controller.TransformModel = transform
        # Do not rebase composite to framing from the previous file/transform.
        stos_transform_controller.discard_composite_display_cache()

        settings.stos.source_image = ImageAndMaskPath(image_fullpath=load_result.source.image_fullpath,
                                                      mask_fullpath=load_result.source.mask_fullpath)
        settings.stos.target_image = ImageAndMaskPath(image_fullpath=load_result.target.image_fullpath,
                                                      mask_fullpath=load_result.target.mask_fullpath)
        contrast_for_loaded_pair(load_result, settings)
        stos_config = pyre.state.get_current_stos_config()
        if stos_config is not None:
            from pyre.stos_registration import (
                resolve_source_and_target_image_data,
                sync_stos_registration_roles,
                wire_stos_state_after_load,
                ensure_mask_viewmodels_from_load,
            )
            wire_stos_state_after_load(
                stos_config,
                image_loader._image_viewmodel_manager,  # type: ignore[attr-defined]
                image_manager=image_loader._image_manager,  # type: ignore[attr-defined]
            )
            ensure_mask_viewmodels_from_load(stos_config, load_result)
            warped, fixed = resolve_source_and_target_image_data(
                image_loader._image_manager,  # type: ignore[attr-defined]
                ViewType.Source.value,
                ViewType.Target.value,
                stos_filename=filename,
                stos=load_result.stos,
                settings_source_image_path=load_result.source.image_fullpath,
                settings_target_image_path=load_result.target.image_fullpath,
            )
            sync_stos_registration_roles(stos_config, warped, fixed)

        StosWindow.update_window_titles(settings, window_manager)
        reset_stos_window_cameras(window_manager)
        return load_result

    @staticmethod
    @inject
    def loadStos(filename: str,
                 image_loader: IImageLoader = Provide[IContainer.image_loader],
                 stos_transform_controller: pyre.state.TransformController = Provide[
                     StosContainer.transform_controller],
                 settings: AppSettings = Provide[IContainer.settings],
                 window_manager: IWindowManager = Provide[IContainer.window_manager],
                 browser_folder: str | None = None,
                 browser_flat_manual: bool = False,
                 browser_basename: str | None = None) -> LoadStosResult | None:
        try:
            stos_transform_controller.cancel_in_flight_registrations()
            load_result = StosWindow.load_stos_data(filename, image_loader=image_loader)
            return StosWindow.apply_stos_load_result(
                filename,
                load_result,
                image_loader=image_loader,
                stos_transform_controller=stos_transform_controller,
                settings=settings,
                window_manager=window_manager,
                browser_folder=browser_folder,
                browser_flat_manual=browser_flat_manual,
                browser_basename=browser_basename,
            )

        except Exception as e:
            print(f"Error loading stos file: {e}")
            pass

    def onSaveWarpedImage(self):
        """Handle Save Warped Image action."""
        if StosWindow._warped_save_in_progress:
            return
        config = pyre.state.get_current_stos_config()
        if config is None:
            QMessageBox.warning(self, "Save warped image", "No STOS session is open.")
            return
        if config.SourceImageViewModel is None or config.TargetImageViewModel is None:
            QMessageBox.warning(
                self,
                "Save warped image",
                "Load both the source and target images before saving the registered image.",
            )
            return
        if config.Transform is None:
            QMessageBox.warning(self, "Save warped image", "No transform is loaded.")
            return

        export = warped_image_export(config.SourceImageViewModel, config.TargetImageViewModel)

        dialog = QFileDialog(self)
        dialog.setWindowTitle("Save registered warped image")
        if StosWindow.imagedirname:
            dialog.setDirectory(StosWindow.imagedirname)
        filter_16bit = "PNG 16-bit (*.png)"
        filter_8bit = "PNG 8-bit (*.png)"
        dialog.setNameFilters([filter_16bit, filter_8bit])
        if warped_image_export_bpp(None, export.source_bpp) == 8:
            dialog.selectNameFilter(filter_8bit)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)

        if dialog.exec() != QFileDialog.DialogCode.Accepted:
            return
        requested_bpp = 8 if dialog.selectedNameFilter() == filter_8bit else None
        bpp = warped_image_export_bpp(requested_bpp, export.source_bpp)

        selected_files = dialog.selectedFiles()
        if not selected_files:
            return

        fullpath = selected_files[0]
        StosWindow.imagedirname = os.path.dirname(fullpath)
        self.filename = os.path.basename(fullpath)
        config.OutputImageFullPath = fullpath  # type: ignore[attr-defined]

        self._submit_async_warped_save(
            fullpath, config.Transform, export.target_shape, export.source_image, bpp)

    def _submit_async_warped_save(
            self,
            fullpath: str,
            transform: nornir_imageregistration.ITransform,
            target_shape: tuple[int, ...],
            source_image: np.ndarray,
            bpp: int | None = None) -> None:
        """Queue a background registered-image write and update UI while in flight."""
        StosWindow._warped_save_in_progress = True
        StosWindow._warped_save_initiator = self
        basename = os.path.basename(fullpath)
        for action in StosWindow._save_warped_menu_actions:
            action.setEnabled(False)
        for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
            if view_type in self._window_manager:
                self._window_manager[view_type].statusBar().showMessage(f"Saving {basename}…")

        future = _warped_save_executor.submit(
            SaveRegisteredWarpedImage,
            fullpath,
            transform,
            target_shape,
            source_image,
            bpp,
        )
        future.add_done_callback(
            lambda completed: qt_post_to_main(StosWindow._on_warped_save_finished, completed, fullpath),
        )

    @classmethod
    def _clear_warped_save_status(cls) -> None:
        """Re-enable Save Warped actions and clear in-flight state."""
        cls._warped_save_in_progress = False
        cls._warped_save_initiator = None
        for action in cls._save_warped_menu_actions:
            action.setEnabled(True)

    @classmethod
    def _on_warped_save_finished(cls, future: Future[None], fullpath: str) -> None:
        """Handle background warped-image save completion on the Qt main thread."""
        initiator = cls._warped_save_initiator
        saved_ok = False
        try:
            try:
                future.result()
                saved_ok = True
            except Exception as exc:
                if initiator is not None:
                    QMessageBox.warning(
                        initiator,
                        "Save warped image failed",
                        f"The image was not saved:\n{exc}",
                    )
                return
        finally:
            if initiator is not None:
                basename = os.path.basename(fullpath)
                for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
                    if view_type in initiator._window_manager:
                        status_bar = initiator._window_manager[view_type].statusBar()
                        if saved_ok:
                            status_bar.showMessage(f"Saved {basename}", 5000)
                        else:
                            status_bar.clearMessage()
            cls._clear_warped_save_status()

    @classmethod
    def browser_load_in_progress(cls) -> bool:
        """True while a Stos Directory load is queued or running and not yet applied."""
        return cls._browser_load_message is not None

    @classmethod
    def _sync_save_stos_actions_enabled(cls) -> None:
        enabled = not cls._stos_save_in_progress and cls._browser_load_message is None
        for action in cls._save_stos_menu_actions:
            action.setEnabled(enabled)

    @staticmethod
    def _stos_status_bars(window_manager: IWindowManager) -> list:
        """Status bars of the open Source/Target/Composite windows.

        Empty when the container is not wired (unit tests that drive the browser alone).
        """
        if isinstance(window_manager, cast(type, Provide)):  # unresolved marker
            return []
        return [window_manager[view_type].statusBar()
                for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite)
                if view_type in window_manager]

    @classmethod
    @inject
    def begin_browser_load(
            cls,
            stos_basename: str,
            window_manager: IWindowManager = Provide[IContainer.window_manager]) -> None:
        """Show "Loading <name>…" on the STOS windows and disable Save STOS until the load ends."""
        message = f"Loading {stos_basename}…"
        cls._browser_load_message = message
        cls._sync_save_stos_actions_enabled()
        for status_bar in cls._stos_status_bars(window_manager):
            status_bar.showMessage(message)

    @classmethod
    @inject
    def end_browser_load(
            cls,
            window_manager: IWindowManager = Provide[IContainer.window_manager]) -> None:
        """Clear the loading status and re-enable Save STOS (after apply, failure or cancel)."""
        message = cls._browser_load_message
        if message is None:
            return
        cls._browser_load_message = None
        cls._sync_save_stos_actions_enabled()
        for status_bar in cls._stos_status_bars(window_manager):
            if status_bar.currentMessage() == message:
                status_bar.clearMessage()

    def onSaveStos(self):
        """Handle Save Stos File action."""
        if (self._transform_controller is None or StosWindow._stos_save_in_progress
                or StosWindow.browser_load_in_progress()):
            return
        fullpath = self._prompt_save_stos_path()
        if fullpath is None:
            return
        if not self._confirm_save_across_volumes(fullpath):
            return
        self._submit_async_stos_save(fullpath)

    def onSubmitToReview(self):
        """Handle File > Submit to Review (review mode)."""
        if (self._transform_controller is None or StosWindow._stos_save_in_progress
                or StosWindow.browser_load_in_progress()):
            return
        from pyre.ui.review_mode import submit_to_review
        submit_to_review(self)

    def _confirm_save_across_volumes(self, fullpath: str) -> bool:
        """Warn when the open pair's images belong to another volume than *fullpath*.

        Returns True to go on saving (no mismatch, or the user chose Save anyway).
        """
        stos = self._settings.stos
        image_paths = [
            None if stos.target_image is None else stos.target_image.image_fullpath,
            None if stos.source_image is None else stos.source_image.image_fullpath,
        ]
        mismatch = stos_volume_mismatch(fullpath, image_paths)
        if mismatch is None:
            return True
        image_lines = "\n".join(
            f"{os.path.normpath(path)}\n    (volume {root})"
            for path, root in mismatch.mismatched_images)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Save STOS to another volume?")
        box.setText(
            "The images in this STOS belong to a different volume than the folder you are "
            "saving to. The pair on screen may not be the one you meant to save.")
        box.setInformativeText(
            f"Saving to volume:\n{mismatch.destination_volume_root}\n\n"
            f"Images:\n{image_lines}")
        save_anyway = box.addButton("Save anyway", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is save_anyway

    def _prompt_save_stos_path(
            self,
            *,
            dialog_title: str = "Choose a Directory",
            initial_path: str | None = None,
    ) -> str | None:
        """Show the save dialog and return the chosen path, or None if cancelled."""
        if self._settings.stos.stos_filename is not None:
            dirname = os.path.dirname(self._settings.stos.stos_filename)
            filename = os.path.basename(self._settings.stos.stos_filename)
        else:
            dirname = os.getcwd()
            filename = None

        browser_folder = self._settings.stos.stos_opened_from_browser_folder
        if browser_folder:
            from pyre.stos_manual_paths import ensure_manual_directory
            if self._settings.stos.stos_browser_flat_manual:
                dirname = browser_folder
            else:
                dirname = ensure_manual_directory(browser_folder)

        if initial_path is not None:
            dirname = os.path.dirname(initial_path) or dirname
            filename = os.path.basename(initial_path)

        dialog = QFileDialog(self)
        dialog.setWindowTitle(dialog_title)
        dialog.setDirectory(dirname)
        dialog.setNameFilter("Stos files (*.stos)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        if filename:
            dialog.selectFile(filename)

        if dialog.exec() != QFileDialog.DialogCode.Accepted:
            return None
        selected_files = dialog.selectedFiles()
        if not selected_files:
            return None
        return selected_files[0]

    def _build_stos_object_for_current_transform(self):
        """Build a StosFile snapshot from the current transform and settings."""
        stos_config = pyre.state.get_current_stos_config()
        control_dim, mapped_dim = stos_image_dims_from_stos_config(stos_config)
        return build_stos_object_for_save(
            self._settings.stos.target_image.image_fullpath,  # type: ignore[union-attr]
            self._settings.stos.source_image.image_fullpath,  # type: ignore[union-attr]
            self._transform_controller.TransformModel,
            self._settings.stos.target_image.mask_fullpath,  # type: ignore[union-attr]
            self._settings.stos.source_image.mask_fullpath,  # type: ignore[union-attr]
            control_image_dim=control_dim,
            mapped_image_dim=mapped_dim,
        )

    def _submit_async_stos_save(self, fullpath: str) -> None:
        """Queue a background STOS write and update UI while in flight."""
        try:
            stos_obj = self._build_stos_object_for_current_transform()
        except ValueError as exc:
            prettyoutput.LogErr(f"Error preparing stos file: {exc}")
            return

        StosWindow._stos_save_in_progress = True
        StosWindow._stos_save_initiator = self
        basename = os.path.basename(fullpath)
        for action in StosWindow._save_stos_menu_actions:
            action.setEnabled(False)
        for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
            if view_type in self._window_manager:
                self._window_manager[view_type].statusBar().showMessage(f"Saving {basename}…")

        future = _stos_save_executor.submit(save_stos_object, stos_obj, fullpath)
        future.add_done_callback(
            lambda completed: qt_post_to_main(StosWindow._on_stos_save_finished, completed, fullpath),
        )

    @classmethod
    def _clear_stos_save_status(cls) -> None:
        """Re-enable Save actions and clear status text on all STOS windows."""
        cls._stos_save_in_progress = False
        cls._stos_save_initiator = None
        cls._sync_save_stos_actions_enabled()

    @classmethod
    def _on_stos_save_finished(cls, future: Future[str], fullpath: str) -> None:
        """Handle background STOS save completion on the Qt main thread."""
        initiator = cls._stos_save_initiator
        retrying = False
        try:
            try:
                saved_path = future.result()
            except Exception as exc:
                if initiator is not None:
                    QMessageBox.warning(
                        initiator,
                        "STOS save failed",
                        f"The file was not saved:\n{exc}",
                    )
                    retry_path = initiator._prompt_save_stos_path(
                        dialog_title="STOS save failed — choose where to retry",
                        initial_path=fullpath,
                    )
                    if (retry_path is not None
                            and initiator._confirm_save_across_volumes(retry_path)):
                        retrying = True
                        initiator._submit_async_stos_save(retry_path)
                return

            if initiator is not None:
                initiator._settings.stos.stos_filename = saved_path
                initiator._transform_controller.mesh_display.stos_saved(saved_path)
                StosWindow.update_window_titles(
                    initiator._settings, initiator._window_manager)
            if cls._folder_browser is not None:
                cls._folder_browser.rescan()
                cls._folder_browser.set_current_file(saved_path)
        finally:
            if initiator is not None:
                for view_type in (ViewType.Source, ViewType.Target, ViewType.Composite):
                    if view_type in initiator._window_manager:
                        initiator._window_manager[view_type].statusBar().clearMessage()
            if not retrying:
                cls._clear_stos_save_status()
