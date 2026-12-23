from collections.abc import Iterable
import os
# import yaml
from fontTools.qu2cu.qu2cu import Point
from pydantic import BaseModel
from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

import nornir_imageregistration.settings
from nornir_imageregistration.settings.stos_brute import StosBruteSettings

# PROVISIONAL: default angle search (degrees) carried from the first Pyre releases, no recorded
# source; a sweep of point-registration success against max angle and step would settle it.
DEFAULT_SEARCH_MAX_ANGLE_DEG: float = 7.5
DEFAULT_SEARCH_ANGLE_STEP_DEG: float = 3

# Brute force "limit image size": images are shrunk so the largest side is this many px
# (commit f45590a, 2013, "Bump the limit on the image Pyre uses for brute force registration").
BRUTE_LIMITED_LARGEST_DIMENSION: int = 818

# Min unmasked fraction of an alignment window before Space registers it (25%, commit faac95f
# "Add masked grid relax"; CHANGELOG.user.md "default 25%").
MASKED_RELAX_MIN_UNMASKED_DEFAULT: float = 0.25

# Choices offered in the grid cell size and grid spacing drop-downs (px); chosen by eye.
GRID_CELL_SIZE_CHOICES: tuple[int, ...] = (256, 512, 1024)
GRID_SPACING_CHOICES: tuple[int, ...] = (128, 192, 256, 384, 512, 768)


class AngleSearchRange(BaseModel):
    max_angle: float = DEFAULT_SEARCH_MAX_ANGLE_DEG  # Maximum +/- deflection angle to rotate images when searching for the best control point alignment
    angle_step_size: float = DEFAULT_SEARCH_ANGLE_STEP_DEG  # Number of degrees to step between search angles

    def __init__(self, max_angle: float = DEFAULT_SEARCH_MAX_ANGLE_DEG,
                 angle_step_size: float = DEFAULT_SEARCH_ANGLE_STEP_DEG):
        super().__init__(max_angle=max_angle, angle_step_size=angle_step_size)

    @staticmethod
    def zero():
        """An angle search range with only 0 degrees"""
        return AngleSearchRange(max_angle=0, angle_step_size=1)

    @property
    def angle_range(self) -> NDArray[np.floating]:
        angles = np.arange(-self.max_angle,
                           stop=self.max_angle + self.angle_step_size,
                           step=self.angle_step_size)  # numpy.linspace(-7.5, 7.5, 11)
        angles = np.union1d(angles, [0])
        return angles

    def __iter__(self):
        return iter(self.angle_range)


# Point alignment window side, px. One value for settings built in code and for saved JSON that lacks the field
# (James, 2026-12-22, review q002323: 256, the value new settings have always had).
DEFAULT_POINT_ALIGNMENT_AREA: int = 256


class PointRegistrationSettings(BaseModel):
    alignment_area: int = DEFAULT_POINT_ALIGNMENT_AREA
    angle_search_range: AngleSearchRange = AngleSearchRange.zero()  # field(default_factory=AngleSearchRange)
    # When True a log-polar estimate appends an angle to angle_search_range, so the
    # search is no longer limited to the angles configured above. Off by default:
    # single-point registration must search only the angles configured here.
    estimate_angle: bool = False

    def __init__(self, alignment_area: int = DEFAULT_POINT_ALIGNMENT_AREA, angle_search_range: AngleSearchRange = AngleSearchRange.zero(),
                 estimate_angle: bool = False):
        super().__init__(alignment_area=alignment_area, angle_search_range=angle_search_range,
                         estimate_angle=estimate_angle)

    @property
    def alignment_area_shape(self) -> NDArray[np.integer]:
        side = self.alignment_area
        return np.array([side, side], dtype=np.int32)

    @property
    def angles_to_search(self) -> NDArray[np.floating]:
        return self.angle_search_range.angle_range


class ImageAndMaskPath(BaseModel):
    image_fullpath: str  # Full path to the image or None if it doesn't exist
    mask_fullpath: str | None  # Full path to the mask or None if it doesn't exist


class GridRefineDefaults(BaseModel):
    """Persisted defaults for Convert to refined grid."""

    # PROVISIONAL: defaults from commit 1ccded6 (2026-07-12) with no recorded measurement; a
    # refine-grid benchmark over cell size, spacing and passes would settle them.
    cell_size: int = 256
    grid_spacing: int = 192
    num_iterations: int = 5
    max_angle: float = 0.0
    angle_step_size: float = 3.0
    # Off: only score max_angle/step (and 0). On: log-polar finds one angle and
    # adds it to that list (still including 0).
    estimate_angle: bool = False
    # Off: skip per-pass UI updates (ConvertTransformToGridTransform is expensive).
    preview_pass_transforms: bool = False
    # Off: CPU convert when pass previews are on. Final result is still converted.
    gpu_preview_grid_convert: bool = False
    # Min unmasked fraction (source AND target alignment window / grid cell).
    # Spacebar registers when both windows meet it; grid points that meet it
    # stay pinned during masked-neighbor relaxation. Default 25%.
    masked_relax_min_unmasked: float = MASKED_RELAX_MIN_UNMASKED_DEFAULT

    def to_angle_search_range(self) -> AngleSearchRange:
        """Build an AngleSearchRange from the stored angle fields."""
        return AngleSearchRange(max_angle=self.max_angle, angle_step_size=self.angle_step_size)


class BruteSearchDefaults(BaseModel):
    """How much Rotate/Translate > Brute Force searches; edited in its dialog, kept across runs.

    The defaults are what the menu item did before the dialog: every angle around the circle
    every 2 degrees, eleven scales, the flipped image too, images shrunk to 818 px.
    """

    full_circle: bool = True
    # +/- degrees around 0 when full_circle is off.
    max_angle: float = 15.0
    angle_step_size: float = 2.0
    search_scale: bool = True
    try_flipped: bool = True
    min_overlap: float = 0.75
    largest_dimension: int = BRUTE_LIMITED_LARGEST_DIMENSION


class StosSettings(BaseModel):
    stos_dirname: str | None = None  # The last directory loaded or saved by the user
    stos_filename: str | None = None  # The last filename loaded or saved by the user
    grid_registration: PointRegistrationSettings = PointRegistrationSettings(
        angle_search_range=AngleSearchRange(max_angle=7.5,
                                            angle_step_size=2.5))  # field(default_factory=PointRegistrationSettings)
    brute_registration: StosBruteSettings = StosBruteSettings(
        method=nornir_imageregistration.settings.SliceToSliceMethod.LogPolar)  # field(default_factory=StosBruteSettings)
    point_registration: PointRegistrationSettings = PointRegistrationSettings()  # Used when the user selects a single point to register
    grid_refine: GridRefineDefaults = GridRefineDefaults()
    brute_search: BruteSearchDefaults = BruteSearchDefaults()
    source_image: ImageAndMaskPath | None = None  # The last source image loaded by the user
    target_image: ImageAndMaskPath | None = None  # The last target image loaded by the user
    stos_opened_from_browser_folder: str | None = None
    stos_browser_flat_manual: bool = False
    stos_file_source: str = "auto"
    stos_browser_basename: str | None = None
    # "mesh" or "rbf". .stos files store RBF transforms as MeshTransform, so the
    # editing type of a loaded mesh cannot be recovered from the file itself.
    open_mesh_transforms_as: str = "mesh"
    # "target" or "source": which point a composite-view drag edits on mesh/RBF transforms.
    # Grid transforms only edit target points, so they always use "target".
    composite_point_drag_space: str = "target"

    @property
    def stos_fullpath(self) -> str | None:
        if self.stos_dirname is not None and self.stos_filename is not None:
            return os.path.join(self.stos_dirname, self.stos_filename)
        elif self.stos_filename is not None:
            return self.stos_filename


class FloatRange(BaseModel):
    max: float
    min: float


class WindowGeometry(BaseModel):
    x: int
    y: int
    width: int
    height: int
    visible: bool = True


class ImageDisplayContrast(BaseModel):
    """Per-image display/registration levels (texture units 0–255)."""

    min: float = 0.0
    max: float = 255.0
    gamma: float = 1.0
    # Gamma follows min/max: it shows the median pixel between them at mid grey (Viking's Auto gamma).
    auto_gamma: bool = False


class ImageFileStamp(BaseModel):
    """What an image file was when its contrast was saved; a rewritten file no longer matches."""

    mtime_ns: int
    size: int
    # The noise step in the PNG's nornir_crush chunk; None for an image that is not crushed.
    crush_step: float | None = None


class SavedImageContrast(ImageDisplayContrast):
    """A contrast in ``UISettings.image_contrasts``, with the stamp of the file it was set for.

    An entry without a stamp, or whose stamp no longer matches the file, is stale and ignored.
    Older Pyre versions ignore the stamp field when they read the settings.
    """

    stamp: ImageFileStamp | None = None


class UISettings(BaseModel):
    zoom_limits: FloatRange = FloatRange(min=0.00390625, max=16)  # Maximum and minimum zoom levels
    control_point_search_radius: float = 10.0  # Radius in pixels to search for control points
    # Draws each control point's session ID next to its glyph in the Source/Target image
    # windows. A debug aid for confirming which point is which without hover-guessing.
    show_control_point_ids: bool = False
    show_mesh_lines: bool = False
    # Colour-blind display: white/black control point glyphs and white mesh lines instead of
    # yellow, which reads like the green target under deuteranopia and protanopia.
    # Off by default; see pyre.display_palette.
    colorblind_display: bool = False
    image_search_paths: list[str] = []  # field(default_factory=list)  # Paths to search for images
    replacement_paths: dict[
        str, str] = {}  # field(default_factory=dict)  # Paths to try replacing when searching for files
    stos_browser_folder: str | None = None  # Last folder opened in the Stos File Browser
    window_geometry: dict[str, WindowGeometry] = {}
    # The contrast of the image shown in each space; kept in step with image_contrasts.
    source_contrast: ImageDisplayContrast = ImageDisplayContrast()
    target_contrast: ImageDisplayContrast = ImageDisplayContrast()
    # Contrast per image file, keyed by pyre.image_contrast.contrast_key(path). An image keeps
    # its own contrast when other pairs are opened in between (James, 2026-11-20, "97) Yes").
    # Each entry carries the file's stamp; one that no longer matches is replaced on load.
    image_contrasts: dict[str, SavedImageContrast] = {}


class AppSettings(BaseModel):
    debug: bool = False
    readme: str = "README.txt"
    # Last Pyre package version whose What's New dialog was shown; None means never.
    last_shown_changelog_version: str | None = None

    ui: UISettings = UISettings()  # field(default_factory=UISettings)
    stos: StosSettings = StosSettings()  # field(default_factory=StosSettings)

