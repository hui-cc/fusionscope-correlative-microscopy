"""Physical resampling and checked image registration of FusionScope channels.

Arrays/shifts are (y, x); affine matrices act on homogeneous (x, y, 1).
NaNs and masks never become signal. Saved transforms are opt-in, and image
similarity is a diagnostic rather than a claim of metrology-grade registration.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.signal import fftconvolve
from skimage.feature import match_template
from skimage.registration import phase_cross_correlation

from corr_microscopy.io import Array, Channel, Geometry, Sample

RegionConvention = Literal["centres", "endpoints"]


def _affine(matrix: Array) -> NDArray[np.float64]:
    result = np.array(matrix, dtype=float, copy=True)
    if result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError("An affine must be a finite 3x3 matrix")
    if (
        not np.allclose(result[2], (0, 0, 1))
        or abs(np.linalg.det(result[:2, :2])) < 1e-15
    ):
        raise ValueError("An affine must have last row (0, 0, 1) and be invertible")
    result.flags.writeable = False
    return result


def transform_points(matrix: Array, xy: Array) -> NDArray[np.float64]:
    """Apply an affine to an (..., 2) array of x/y points."""
    points = np.asarray(xy, dtype=float)
    if points.ndim < 1 or points.shape[-1] != 2 or not np.isfinite(points).all():
        raise ValueError("Points must be finite with shape (..., 2)")
    affine = _affine(matrix)
    return points @ affine[:2, :2].T + affine[:2, 2]


@dataclass(frozen=True)
class ReferenceGrid:
    """Raster-to-stage affine in µm, including signed axes and rotation.

    Explicit frame endpoints follow the authors' N-1 convention. Region-only
    exports default to pixel centres across the saved scan bounds (pitch W/N).
    This assumption is recorded in ``convention`` and can be overridden with
    ``region_convention='endpoints'`` to assess the alternative convention.
    Rotation is counterclockwise about the saved stage origin in x/y space.
    """

    shape: tuple[int, int]
    pixel_to_stage_um: Array = field(repr=False)
    convention: str = "frame_endpoints"

    def __post_init__(self) -> None:
        if len(self.shape) != 2 or any(
            not isinstance(n, (int, np.integer)) or n < 2 for n in self.shape
        ):
            raise ValueError(
                "A grid requires two integer dimensions of at least two pixels"
            )
        object.__setattr__(self, "pixel_to_stage_um", _affine(self.pixel_to_stage_um))

    @property
    def pixel_size_um(self) -> tuple[float, float]:
        return tuple(
            float(x) for x in np.linalg.norm(self.pixel_to_stage_um[:2, :2], axis=0)
        )

    def to_stage(self, xy: Array) -> Array:
        return transform_points(self.pixel_to_stage_um, xy)

    def to_pixel(self, stage_xy_um: Array) -> Array:
        return transform_points(np.linalg.inv(self.pixel_to_stage_um), stage_xy_um)


def grid_from_geometry(
    geometry: Geometry,
    shape_yx: tuple[int, int],
    *,
    region_convention: RegionConvention = "centres",
    apply_rotation: bool = True,
) -> ReferenceGrid:
    """Construct an explicit physical grid without changing the IO geometry."""
    if region_convention not in {"centres", "endpoints"}:
        raise ValueError("region_convention must be centres or endpoints")
    rows, cols = shape_yx
    if rows < 2 or cols < 2:
        raise ValueError("A grid requires at least two pixels per dimension")
    width, height = geometry.scan_size_um
    if not np.isfinite((width, height)).all() or min(width, height) <= 0:
        raise ValueError("Scan dimensions must be finite and positive")
    if geometry.frame_extent_um is not None:
        x0, x1, y0, y1 = geometry.frame_extent_um
        dx, dy = (x1 - x0) / (cols - 1), (y1 - y0) / (rows - 1)
        offset = np.zeros(2)
        convention = "frame_endpoints"
    else:
        if geometry.stage_origin_um is None:
            raise ValueError("Stage origin is required for a physical reference grid")
        x0, y0 = geometry.stage_origin_um
        endpoints = region_convention == "endpoints"
        dx = width / (cols - 1 if endpoints else cols)
        dy = height / (rows - 1 if endpoints else rows)
        offset = np.zeros(2) if endpoints else np.array((dx, dy)) / 2
        convention = f"region_{region_convention}"
    angle = np.deg2rad(geometry.rotation_deg or 0) if apply_rotation else 0
    rotation = np.array(
        ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle)))
    )
    matrix = np.eye(3)
    matrix[:2, :2] = rotation @ np.diag((dx, dy))
    matrix[:2, 2] = np.array((x0, y0)) + rotation @ offset
    return ReferenceGrid(shape_yx, matrix, convention)


def build_reference_grid(
    reference: Channel,
    shape_yx: tuple[int, int] | None = None,
    *,
    region_convention: RegionConvention = "centres",
    apply_rotation: bool = True,
) -> ReferenceGrid:
    if reference.geometry is None or len(reference.shape) != 2:
        raise ValueError("Reference must be a 2D channel with physical geometry")
    return grid_from_geometry(
        reference.geometry,
        shape_yx or reference.shape,
        region_convention=region_convention,
        apply_rotation=apply_rotation,
    )


@dataclass(frozen=True)
class AlignmentMetrics:
    valid_pixels: int
    rmse: float
    correlation: float
    mask_iou: float


@dataclass(frozen=True)
class Refinement:
    shift_yx_pixels: tuple[float, float]
    shift_xy_um: tuple[float, float]
    accepted: bool
    correlation_before: float
    correlation_after: float
    reason: str


@dataclass(frozen=True)
class RegistrationResult:
    grid: ReferenceGrid
    data: Array = field(repr=False)
    valid_mask: NDArray[np.bool_] = field(repr=False)
    source_to_reference_xy: Array = field(repr=False)
    method: str = "metadata"
    notes: tuple[str, ...] = ()
    refinement: Refinement | None = None

    @property
    def overlap_fraction(self) -> float:
        return float(np.mean(self.valid_mask))


def _mask(mask: Array | None, shape: tuple[int, int]) -> NDArray[np.bool_]:
    if mask is None:
        return np.ones(shape, dtype=bool)
    array = np.asarray(mask)
    if array.shape != shape:
        raise ValueError(f"Mask shape {array.shape} does not match {shape}")
    return np.isfinite(array) & (array != 0)


def _warp(
    data: Array,
    valid: Array,
    forward_xy: Array,
    shape: tuple[int, int],
    order: int,
) -> tuple[Array, NDArray[np.bool_]]:
    """Conservative interpolation: require every weighted neighbour to be valid."""
    if order not in (0, 1):
        raise ValueError("Interpolation order must be 0 (masks) or 1 (linear)")
    inverse = np.linalg.inv(_affine(forward_xy)).copy()
    # Avoid numerical inversion noise dropping identity edge rows/columns.
    rounded = np.rint(inverse)
    inverse[np.abs(inverse - rounded) < 1e-10] = rounded[
        np.abs(inverse - rounded) < 1e-10
    ]
    matrix, offset = inverse[:2, :2][::-1, ::-1], inverse[:2, 2][::-1]
    kwargs = {
        "matrix": matrix,
        "offset": offset,
        "output_shape": shape,
        "order": order,
        "mode": "constant",
        "cval": 0.0,
        "prefilter": False,
    }
    weights = ndimage.affine_transform(np.asarray(valid, dtype=float), **kwargs)
    values = ndimage.affine_transform(np.where(valid, data, 0).astype(float), **kwargs)
    support = weights >= 1 - 1e-7
    values[~support] = np.nan
    return values, support


def resample_array(
    data: Array,
    source_grid: ReferenceGrid,
    reference_grid: ReferenceGrid,
    *,
    source_mask: Array | None = None,
    reference_mask: Array | None = None,
    stage_transform_um: Array | None = None,
    pixel_transform_xy: Array | None = None,
    order: Literal[0, 1] = 1,
) -> RegistrationResult:
    """Resample a 2D image using physical geometry or an explicit forward affine.

    A stage transform maps moving-stage µm to reference-stage µm (e.g. matched
    landmarks across experiments). Pixel transforms bypass metadata coordinates
    and map original source (x, y) pixels directly to reference (x, y) pixels.
    Out-of-field or invalid interpolation footprints become NaN. No extrapolation,
    intensity scaling, or wraparound is performed. Resampling is not integration
    of EDS counts or an anti-aliasing filter for quantitative downsampling.
    """
    array = np.asarray(data)
    if array.ndim != 2 or array.shape != source_grid.shape:
        raise ValueError("Data must be 2D and match the source grid")
    if stage_transform_um is not None and pixel_transform_xy is not None:
        raise ValueError("Supply either a stage affine or a pixel affine, not both")
    if pixel_transform_xy is not None:
        forward = _affine(pixel_transform_xy)
        method = "pixel_affine"
    else:
        stage = np.eye(3) if stage_transform_um is None else _affine(stage_transform_um)
        forward = (
            np.linalg.inv(reference_grid.pixel_to_stage_um)
            @ stage
            @ source_grid.pixel_to_stage_um
        )
        method = "metadata" if stage_transform_um is None else "stage_affine"
    valid = np.isfinite(array) & _mask(source_mask, source_grid.shape)
    values, support = _warp(array, valid, forward, reference_grid.shape, order)
    support &= _mask(reference_mask, reference_grid.shape)
    values[~support] = np.nan
    values.flags.writeable = support.flags.writeable = False
    notes = (
        ()
        if support.any()
        else ("No valid physical overlap; no registration inferred.",)
    )
    return RegistrationResult(
        reference_grid, values, support, _affine(forward), method, notes
    )


def resample_channel(
    moving: Channel,
    reference: Channel | ReferenceGrid,
    *,
    region_convention: RegionConvention = "centres",
    apply_rotation: bool = True,
    reference_mask: Array | None = None,
    stage_transform_um: Array | None = None,
    pixel_transform_xy: Array | None = None,
) -> RegistrationResult:
    """Place a channel on the chosen raster, respecting explicit linked masks.

    Pass any separately saved nominal overlap as ``reference_mask`` explicitly;
    feature-aligned exports are not automatically constrained by coordinate masks.
    """
    source_grid = build_reference_grid(
        moving, region_convention=region_convention, apply_rotation=apply_rotation
    )
    if isinstance(reference, Channel):
        target_grid = build_reference_grid(
            reference,
            region_convention=region_convention,
            apply_rotation=apply_rotation,
        )
        target_mask = reference.valid_mask & _mask(reference_mask, reference.shape)
    else:
        target_grid, target_mask = reference, reference_mask
    return resample_array(
        moving.data,
        source_grid,
        target_grid,
        source_mask=moving.valid_mask,
        reference_mask=target_mask,
        stage_transform_um=stage_transform_um,
        pixel_transform_xy=pixel_transform_xy,
        order=0 if moving.kind == "overlap_mask" else 1,
    )


def alignment_metrics(
    reference: Array,
    moving: Array,
    *,
    reference_mask: Array | None = None,
    moving_mask: Array | None = None,
) -> AlignmentMetrics:
    a, b = np.asarray(reference), np.asarray(moving)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("Metrics require matching 2D arrays")
    am = np.isfinite(a) & _mask(reference_mask, a.shape)
    bm = np.isfinite(b) & _mask(moving_mask, b.shape)
    common = am & bm
    count, union = int(common.sum()), int((am | bm).sum())
    rmse, correlation = float("nan"), float("nan")
    if count:
        av, bv = a[common].astype(float), b[common].astype(float)
        rmse = float(np.sqrt(np.mean((av - bv) ** 2)))
        av, bv = av - av.mean(), bv - bv.mean()
        denominator = np.linalg.norm(av) * np.linalg.norm(bv)
        if denominator > 0:
            correlation = float(np.clip(np.dot(av, bv) / denominator, -1, 1))
    return AlignmentMetrics(count, rmse, correlation, count / union if union else 0.0)


def compare_saved(result: RegistrationResult, saved: Channel) -> AlignmentMetrics:
    """Compare against a saved export on the same physical raster, including masks."""
    aligned = resample_channel(saved, result.grid)
    return alignment_metrics(
        aligned.data,
        result.data,
        reference_mask=aligned.valid_mask,
        moving_mask=result.valid_mask,
    )


@dataclass(frozen=True)
class OverlapMaskComparison:
    direct_iou: float
    flipped_y_iou: float
    orientation: Literal["native", "flipped_y"]
    accepted: bool
    aligned_mask: NDArray[np.bool_] = field(repr=False)


def compare_overlap_mask(
    result: RegistrationResult,
    saved_mask: Array,
    *,
    minimum_iou: float = 0.95,
) -> OverlapMaskComparison:
    """Diagnose saved mask row convention against computed physical overlap.

    Polymer nominal masks use a reversed row direction relative to frame_info.
    Compare both orientations explicitly, reporting their IoUs. This only uses
    footprint geometry, never shifts image content. The returned array is a
    copy. Apply it only if ``accepted`` and its provenance suits the scan;
    finite signal gaps can reduce IoU without indicating a convention problem.
    The saved mask must already have the reference raster's shape and bounds.
    """
    if not 0 <= minimum_iou <= 1:
        raise ValueError("minimum_iou must be between zero and one")
    mask = _mask(saved_mask, result.grid.shape)

    def iou(candidate: Array) -> float:
        union = int(np.count_nonzero(candidate | result.valid_mask))
        return (
            float(np.count_nonzero(candidate & result.valid_mask) / union)
            if union
            else 0.0
        )

    direct, flipped = iou(mask), iou(mask[::-1])
    reverse = flipped > direct + 1e-12
    aligned = np.array(mask[::-1] if reverse else mask, copy=True)
    aligned.flags.writeable = False
    return OverlapMaskComparison(
        direct,
        flipped,
        "flipped_y" if reverse else "native",
        max(direct, flipped) >= minimum_iou,
        aligned,
    )


def apply_overlap_mask(result: RegistrationResult, mask: Array) -> RegistrationResult:
    """Restrict an existing registration to an explicitly chosen reference mask."""
    valid = result.valid_mask & _mask(mask, result.grid.shape)
    data = np.where(valid, result.data, np.nan)
    data.flags.writeable = valid.flags.writeable = False
    return replace(
        result,
        data=data,
        valid_mask=valid,
        notes=result.notes + ("Explicit reference overlap mask applied.",),
    )


def saved_alignment(
    source: Channel, reference: Channel, saved: Channel
) -> RegistrationResult:
    """Reproduce a documented brass feature affine, or its coordinate-only map.

    Explicit saved scale and translation take precedence over scan metadata;
    they use the original pixel convention of the dataset authors.
    """
    transform = saved.metadata.get("registration_transform", {})
    if "native_pixel_scale_ratio_sem_per_afm_x" not in transform:
        return resample_channel(source, reference)
    if saved.aligned_to != "SEM" or source.kind != "afm_topography":
        raise ValueError("This saved transform describes an AFM-to-SEM map")
    sx, sy = (
        float(transform[f"native_pixel_scale_ratio_sem_per_afm_{axis}"])
        for axis in ("x", "y")
    )
    angle = np.deg2rad(float(transform.get("rotation_degrees", 0)))
    rotation = np.array(
        ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle)))
    )
    affine = np.eye(3)
    affine[:2, :2] = rotation @ np.diag((sx, sy))
    affine[:2, 2] = transform["anchor_translation_sem_grid_pixels"]
    return replace(
        resample_channel(source, reference, pixel_transform_xy=affine),
        method="saved_feature_affine",
        notes=(
            "Saved landmark transform; reproducing an export is not independent validation.",
        ),
    )


def fit_landmark_affine(source_xy: Array, reference_xy: Array) -> Array:
    """Fit a source-to-reference affine from >=3 noncollinear matched landmarks.

    Coordinates may be pixels or µm, but must use the same units on both sides.
    The returned affine can be supplied to pixel_transform_xy/stage_transform_um.
    """
    source, target = (
        np.asarray(source_xy, dtype=float),
        np.asarray(reference_xy, dtype=float),
    )
    if (
        source.ndim != 2
        or source.shape != target.shape
        or source.shape[1] != 2
        or len(source) < 3
    ):
        raise ValueError("Supply matching (N, 2) landmark arrays with N >= 3")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Landmarks must be finite")
    design = np.column_stack((source, np.ones(len(source))))
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("Source landmarks must be noncollinear")
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    affine = np.eye(3)
    affine[:2] = coefficients.T
    return _affine(affine)


def _features(data: Array, valid: Array, mode: str) -> Array:
    values = np.where(valid, data, np.median(data[valid])).astype(float)
    if mode == "gradient":
        values = np.hypot(ndimage.sobel(values, axis=0), ndimage.sobel(values, axis=1))
    elif mode != "intensity":
        raise ValueError("feature_mode must be intensity or gradient")
    return values - values[valid].mean()


def refine_alignment(
    reference: Array,
    moving: RegistrationResult,
    *,
    reference_mask: Array | None = None,
    upsample_factor: int = 20,
    max_shift_pixels: float = 25,
    min_correlation: float = 0.3,
    min_improvement: float = 0.001,
    min_overlap_pixels: int = 64,
    feature_mode: Literal["intensity", "gradient"] = "intensity",
) -> RegistrationResult:
    """Propose a bounded translation by phase cross-correlation, then validate it.

    Full rasters support subpixel estimation; masked PCC returns integer shifts
    (a scikit-image limitation). Shift sign is the displacement applied to the
    moving image, in (row, column) order. Candidates must improve correlation on
    the *same* common support and retain >=50% of the original overlap. Rejected
    candidates leave the original result intact and carry an explicit reason.
    For differing modality contrast, gradient features can be requested.
    """
    ref = np.asarray(reference)
    if ref.ndim != 2 or ref.shape != moving.grid.shape:
        raise ValueError("Reference must match the registration grid")
    if upsample_factor < 1 or max_shift_pixels < 0 or min_overlap_pixels < 4:
        raise ValueError(
            "Invalid refinement sampling, shift bound, or overlap threshold"
        )
    if not -1 <= min_correlation <= 1 or min_improvement < 0:
        raise ValueError("Invalid refinement correlation threshold")
    rm = np.isfinite(ref) & _mask(reference_mask, ref.shape)
    mm = np.isfinite(moving.data) & moving.valid_mask
    common = rm & mm
    shift = np.zeros(2)
    before = after = float("nan")

    def rejected(reason: str) -> RegistrationResult:
        physical = moving.grid.pixel_to_stage_um[:2, :2] @ shift[::-1]
        info = Refinement(
            tuple(float(x) for x in shift),
            tuple(float(x) for x in physical),
            False,
            before,
            after,
            reason,
        )
        return replace(moving, refinement=info)

    if common.sum() < min_overlap_pixels:
        return rejected("Insufficient valid overlap for image refinement")
    rf, mf = _features(ref, rm, feature_mode), _features(moving.data, mm, feature_mode)
    if np.std(rf[common]) < 1e-12 or np.std(mf[common]) < 1e-12:
        return rejected("Flat images do not constrain alignment")
    if rm.all() and mm.all():
        shift, _, _ = phase_cross_correlation(
            rf, mf, upsample_factor=upsample_factor, normalization=None
        )
        precision_note = "subpixel phase cross-correlation"
    else:
        shift, _, _ = phase_cross_correlation(
            rf, mf, reference_mask=rm, moving_mask=mm, overlap_ratio=0.5
        )
        precision_note = "masked cross-correlation (integer-pixel precision)"
    if not np.isfinite(shift).all() or np.linalg.norm(shift) > max_shift_pixels:
        return rejected("Proposed shift exceeds the fine-alignment bound")
    translation = np.eye(3)
    translation[:2, 2] = shift[::-1]
    candidate, valid = _warp(moving.data, mm, translation, moving.grid.shape, 1)
    valid &= rm
    same_support = common & valid
    if same_support.sum() < max(min_overlap_pixels, 0.5 * common.sum()):
        return rejected("Proposed shift discards too much common support")
    shifted_features, _ = _warp(mf, mm, translation, moving.grid.shape, 1)
    before = alignment_metrics(
        rf, mf, reference_mask=same_support, moving_mask=same_support
    ).correlation
    after = alignment_metrics(
        rf, shifted_features, reference_mask=same_support, moving_mask=same_support
    ).correlation
    if (
        not np.isfinite(after)
        or after < min_correlation
        or after < before + min_improvement
    ):
        return rejected(
            "Image evidence does not meet correlation/improvement thresholds"
        )
    candidate[~valid] = np.nan
    candidate.flags.writeable = valid.flags.writeable = False
    physical = moving.grid.pixel_to_stage_um[:2, :2] @ shift[::-1]
    info = Refinement(
        tuple(float(x) for x in shift),
        tuple(float(x) for x in physical),
        True,
        before,
        after,
        precision_note,
    )
    return RegistrationResult(
        moving.grid,
        candidate,
        valid,
        _affine(translation @ moving.source_to_reference_xy),
        "image_refined",
        moving.notes,
        info,
    )


@dataclass(frozen=True)
class OverviewLocation:
    accepted: bool
    correlation: float
    second_correlation: float
    origin_xy_pixels: tuple[float, float]
    source_to_overview_xy: Array = field(repr=False)
    stage_transform_um: Array = field(repr=False)
    reason: str


def locate_in_overview(
    field: Channel,
    overview: Channel,
    *,
    minimum_correlation: float = 0.6,
    minimum_peak_margin: float = 0.05,
    region_convention: RegionConvention = "centres",
    feature_mode: Literal["intensity", "gradient"] = "intensity",
) -> OverviewLocation:
    """Locate a fine-field image in a separate overview at the known physical scale.

    Rotation/pitch determine the template affine; translation is searched over
    the full overview, independent of incompatible stage origins. Downsampling
    for template matching is anti-aliased. Match confidence and a spatially
    separated second peak must pass thresholds before a placement is accepted.
    A rejected candidate is returned for inspection, never silently applied.
    An accepted match still requires scientific assessment across experiments.
    """
    if not 0 <= minimum_correlation <= 1 or minimum_peak_margin < 0:
        raise ValueError("Invalid overview matching thresholds")
    source_grid = build_reference_grid(field, region_convention=region_convention)
    target_grid = build_reference_grid(overview, region_convention=region_convention)
    linear = np.linalg.solve(
        target_grid.pixel_to_stage_um[:2, :2], source_grid.pixel_to_stage_um[:2, :2]
    )
    rows, cols = source_grid.shape
    corners = (
        np.array(((0, 0), (cols - 1, 0), (0, rows - 1), (cols - 1, rows - 1)))
        @ linear.T
    )
    low, high = corners.min(axis=0), corners.max(axis=0)
    template_shape = tuple(int(x) for x in np.floor(high - low)[::-1] + 1)
    if min(template_shape) < 4 or any(
        a >= b for a, b in zip(template_shape, target_grid.shape)
    ):
        raise ValueError(
            "Fine-field template must be at least 4 pixels and smaller than the overview"
        )
    forward = np.eye(3)
    forward[:2, :2], forward[:2, 2] = linear, -low
    valid = field.valid_mask
    if valid.mean() < 0.95:
        raise ValueError(
            "Fine field needs at least 95% finite coverage for overview matching"
        )
    # Blur source before reducing resolution, normalizing around missing pixels.
    reduction = np.linalg.norm(np.linalg.inv(linear), axis=0)[::-1]
    sigma = np.maximum(0, (reduction - 1) / 2)
    weights = ndimage.gaussian_filter(valid.astype(np.float32), sigma=sigma)
    blurred = ndimage.gaussian_filter(
        np.where(valid, field.data, 0).astype(np.float32), sigma=sigma
    )
    blurred = np.divide(
        blurred, weights, out=np.zeros_like(blurred), where=weights > 1e-6
    )
    template, template_valid = _warp(blurred, valid, forward, template_shape, 1)
    if template_valid.mean() < 0.95:
        raise ValueError(
            "Rotated template has insufficient rectangular support; supply landmarks"
        )
    overview_valid = overview.valid_mask
    if overview_valid.sum() < np.prod(template_shape):
        raise ValueError("Overview has insufficient valid pixels")
    ref = _features(overview.data, overview_valid, feature_mode)
    moving = _features(template, template_valid, feature_mode)
    if np.std(moving[template_valid]) < 1e-12 or np.std(ref[overview_valid]) < 1e-12:
        raise ValueError("Flat images cannot locate a field")
    scores = match_template(ref, moving, pad_input=False)
    coverage = fftconvolve(
        overview_valid.astype(float), np.ones(template_shape), mode="valid"
    )
    scores[coverage < np.prod(template_shape) - 0.01] = -np.inf
    if not np.isfinite(scores).any():
        raise ValueError(
            "No fully valid overview window matches the template footprint"
        )
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    score = float(scores[y, x])
    other = scores.copy()
    ry, rx = max(1, template_shape[0] // 2), max(1, template_shape[1] // 2)
    other[max(0, y - ry) : y + ry + 1, max(0, x - rx) : x + rx + 1] = -np.inf
    second = float(np.max(other))
    translation = np.eye(3)
    translation[:2, 2] = (x, y)
    placement = _affine(translation @ forward)
    stage_transform = _affine(
        target_grid.pixel_to_stage_um
        @ placement
        @ np.linalg.inv(source_grid.pixel_to_stage_um)
    )
    accepted = score >= minimum_correlation and score - second >= minimum_peak_margin
    reason = (
        "Image match passes correlation and uniqueness thresholds"
        if accepted
        else "No confident unique image match across the separate experiments"
    )
    origin = transform_points(placement, np.array((0, 0)))
    return OverviewLocation(
        accepted,
        score,
        second,
        tuple(float(v) for v in origin),
        placement,
        stage_transform,
        reason,
    )


@dataclass(frozen=True)
class WireRegistration:
    reference60: ReferenceGrid
    nested20_on60: dict[str, RegistrationResult]
    field60_on_overview: RegistrationResult
    overview_location: OverviewLocation | None


def register_wire(
    sample: Sample,
    *,
    reference_shape: tuple[int, int] = (1000, 1000),
    locate_overview: bool = True,
    overview_stage_transform_um: Array | None = None,
    minimum_correlation: float = 0.6,
    region_convention: RegionConvention = "centres",
) -> WireRegistration:
    """Map nested 20 µm AFM channels into the 60 µm field and assess its overview.

    The overview is a different experiment. Default metadata placement reports
    no overlap for these exports. A confident scale-aware image match or an
    explicit landmark stage affine can establish a candidate placement instead.
    ``reference_shape`` limits memory; the original 60 µm SE raster is 4000².
    """
    if sample.name != "wire":
        raise ValueError("register_wire requires the wire sample")
    fine, overview = sample["se_60um_4000px"], sample["se_700um_1000px"]
    grid = build_reference_grid(
        fine, reference_shape, region_convention=region_convention
    )
    field = resample_channel(fine, grid, region_convention=region_convention)
    nested = {
        c.key: resample_channel(
            c,
            grid,
            reference_mask=field.valid_mask,
            region_convention=region_convention,
        )
        for c in sample.channels.values()
        if c.area == "20um"
    }
    location = None
    result = resample_channel(
        fine,
        overview,
        region_convention=region_convention,
        stage_transform_um=overview_stage_transform_um,
    )
    if overview_stage_transform_um is not None:
        result = replace(
            result,
            notes=("Explicit cross-experiment stage affine supplied by caller.",),
        )
    elif locate_overview:
        location = locate_in_overview(
            fine,
            overview,
            minimum_correlation=minimum_correlation,
            region_convention=region_convention,
        )
        if location.accepted:
            result = replace(
                resample_channel(
                    fine,
                    overview,
                    pixel_transform_xy=location.source_to_overview_xy,
                    region_convention=region_convention,
                ),
                method="overview_image_match",
                notes=(location.reason,),
            )
        else:
            result = replace(result, notes=result.notes + (location.reason,))
    return WireRegistration(grid, nested, result, location)
