"""Local measurements used in the three FusionScope reports."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk

from .io import Channel, Sample
from .registration import (
    ReferenceGrid,
    build_reference_grid,
    resample_channel,
)


def segment_brass(
    se: np.ndarray,
    landmark_xy: tuple[int, int],
    pitch_xy: tuple[float, float],
    sigma: float = 1,
    cutoff: float = 4,
    closing: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dark interior, bright margin and a local reference band from SE only."""
    x, y = landmark_xy
    dx, dy = pitch_xy
    se1 = ndi.gaussian_filter(se.astype(float), 1)
    dark_limit = np.percentile(se1, 2)
    labels, _ = ndi.label(se1 < dark_limit)

    def landmark_component(labels):
        candidates = labels[y - 10 : y + 11, x - 10 : x + 11]
        ids = np.unique(candidates[candidates > 0])
        if not len(ids):
            raise ValueError("No dark SE component near landmark")
        sizes = np.bincount(labels.ravel())
        return labels == ids[np.argmax(sizes[ids])]

    anchor_distance = ndi.distance_transform_edt(
        ~landmark_component(labels), sampling=(dy, dx)
    )
    matrix_band = (anchor_distance >= 1) & (anchor_distance <= 2)
    se_background_level = np.median(se1[matrix_band])
    spread = 1.4826 * np.median(abs(se1[matrix_band] - se_background_level))

    image = ndi.gaussian_filter(se.astype(float), sigma)
    dark, _ = ndi.label(image < dark_limit)
    core = landmark_component(dark)
    distance = ndi.distance_transform_edt(~core, sampling=(dy, dx))
    score = (image - se_background_level) / spread
    support = (distance <= 1) & (score > cutoff * 0.75)
    bright, count = ndi.label(support)
    hits = np.bincount(bright[support & (score > cutoff)], minlength=count + 1)
    near = np.bincount(bright[distance <= 0.2], minlength=count + 1)
    keep = (hits >= 25) & (near > 0)
    keep[0] = False
    outline = core | keep[bright]
    if closing:
        outline |= ndi.binary_closing(outline, iterations=closing)
    return core, outline & ~core, matrix_band


def brass_envelope(se_contrast: np.ndarray, radius: int = 8) -> np.ndarray:
    """Close the combined interior and margin, retaining every classified pixel."""
    joined = ndi.binary_closing(se_contrast, structure=disk(radius))
    filled = ndi.binary_fill_holes(joined)
    # Smooth only the envelope, retaining every original classified pixel.
    return ndi.binary_fill_holes(
        (ndi.gaussian_filter(filled.astype(float), 2) >= 0.5) | se_contrast
    )


def eds_object(cu_map: np.ndarray, zn_map: np.ndarray, pct: float = 1) -> np.ndarray:
    """Find the connected low Cu and Zn signal patch on the native brass EDS grid."""
    combined = np.sqrt((cu_map / np.median(cu_map)) * (zn_map / np.median(zn_map)))
    smooth = ndi.gaussian_filter(combined.astype(float), 0.8)
    labels, _ = ndi.label(smooth <= np.percentile(smooth, pct))
    return labels == labels.flat[smooth.argmin()]


def peak_window(
    energy_kev: np.ndarray,
    center: float,
    width: float = 0.105,
    side_inner: float = 0.15,
    side_outer: float = 0.21,
) -> np.ndarray:
    """Return original-energy bin weights for a peak minus its linear continuum."""
    rel = energy_kev - center
    peak = np.abs(rel) <= width
    sides = (np.abs(rel) > side_inner) & (np.abs(rel) <= side_outer)
    design = np.column_stack((np.ones(sides.sum()), rel[sides]))
    weights = np.zeros(energy_kev.shape)
    weights[peak] = 1
    weights[sides] = -np.array([peak.sum(), rel[peak].sum()]) @ np.linalg.pinv(design)
    return weights


def peak_ratio(
    spectrum: np.ndarray, copper_weights: np.ndarray, zinc_weights: np.ndarray
) -> tuple[float, float]:
    """Return net K-line area ratio and its approximate 95% counting half-width."""
    cu = float(copper_weights @ spectrum)
    zn = float(zinc_weights @ spectrum)
    value = cu / zn
    variance = (copper_weights**2 @ spectrum) / cu**2 + (
        zinc_weights**2 @ spectrum
    ) / zn**2
    return value, 1.96 * abs(value) * float(np.sqrt(variance))


@dataclass(frozen=True)
class WireOverview:
    grid: ReferenceGrid
    outline: np.ndarray
    interior: np.ndarray
    target_xy: tuple[int, int]
    transect_columns: np.ndarray
    stage_points_um: np.ndarray
    cutoff_span_um: float


def wire_overview_target(
    sample: Sample,
    *,
    sn_cutoffs: tuple[float, float, float] = (0.07, 0.10, 0.13),
    transect_half_length_um: float = 30,
) -> WireOverview:
    """Place a transect across the internal Sn-envelope edge in the overview frame."""
    channels = [sample[f"eds_{e}_700um_1000px"] for e in ("Cu", "Nb", "Sn")]
    grid = build_reference_grid(channels[0])
    dx, _ = grid.pixel_size_um
    row, col = (n // 2 for n in grid.shape)

    def central_domain(mask: np.ndarray) -> np.ndarray:
        labels, _ = ndi.label(mask)
        label = labels[row, col]
        if not label:
            raise ValueError("The chosen cutoff excluded the centre of the wire")
        return ndi.binary_fill_holes(labels == label)

    outline = central_domain(
        ndi.gaussian_filter(np.maximum.reduce([c.data for c in channels]), 4) > 0.30
    )
    sn = ndi.gaussian_filter(channels[2].data, 10)
    cores = [central_domain(sn > cutoff) & outline for cutoff in sn_cutoffs]
    right = [int(np.flatnonzero(core[row])[-1]) for core in cores]
    target_col = right[1]
    half_length = int(transect_half_length_um / dx)
    cols = np.arange(
        max(0, target_col - half_length),
        min(grid.shape[1], target_col + half_length + 1),
    )
    points = grid.to_stage(
        np.array([[target_col, row], [cols[0], row], [cols[-1], row]])
    )
    return WireOverview(
        grid,
        outline,
        cores[1],
        (target_col, row),
        cols,
        points,
        (max(right) - min(right)) * dx,
    )


@dataclass(frozen=True)
class WireHeightComparison:
    height60: Channel
    height20: Channel
    detail60: np.ndarray
    detail20: np.ndarray
    raster_r: float
    detail_r: float
    coordinate_r: float


def compare_wire_heights(sample: Sample) -> WireHeightComparison:
    """Distinguish image-index similarity from agreement at nominal stage positions."""
    coarse = sample["afm_topography_retrace_60um_500px"]
    fine = sample["afm_topography_retrace_20um_500px"]
    coarse_detail, fine_detail = [
        c.data - ndi.gaussian_filter(c.data, 10) for c in (coarse, fine)
    ]
    placed = resample_channel(coarse, fine)
    common = placed.valid_mask & fine.valid_mask
    return WireHeightComparison(
        coarse,
        fine,
        coarse_detail,
        fine_detail,
        float(np.corrcoef(coarse.data.ravel(), fine.data.ravel())[0, 1]),
        float(np.corrcoef(coarse_detail.ravel(), fine_detail.ravel())[0, 1]),
        float(np.corrcoef(placed.data[common], fine.data[common])[0, 1]),
    )


def row_center(a: np.ndarray) -> np.ndarray:
    """Remove scan-line offsets using each line's median."""
    return a - np.nanmedian(a, axis=1, keepdims=True)
