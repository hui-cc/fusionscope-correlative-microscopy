"""Material measurements shared by the submission and its methods notebook."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture

from .io import Channel, Sample
from .planner import native_membership
from .registration import (
    ReferenceGrid,
    build_reference_grid,
    grid_from_geometry,
    resample_channel,
)


def brass_inclusion_mask(
    se: np.ndarray,
    landmark_xy: tuple[int, int],
    percentile: float = 2,
) -> np.ndarray:
    """Outline the dark SE component at the dataset authors' landmark."""
    filtered = ndi.gaussian_filter(se, 4)
    labels, _ = ndi.label(filtered < np.percentile(filtered, percentile))
    x, y = landmark_xy
    label = labels[y, x]
    if not label:
        raise ValueError("Dark component does not include the authors' landmark")
    return ndi.binary_fill_holes(labels == label)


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
class BrassDomains:
    grid: ReferenceGrid
    inclusion: np.ndarray
    matrix_masks: tuple[np.ndarray, np.ndarray]
    band_k_ratios: tuple[np.ndarray, np.ndarray]


def measure_brass_domains(
    sample: Sample, *, outline_percentile: float = 2, membership: float = 0.9
) -> BrassDomains:
    """Group native Cu/Zn signals, then measure original-energy spectra in band interiors."""
    se = sample["sem_secondary_electron"]
    grid = build_reference_grid(se)
    registration = next(
        value
        for key, value in sample.documents.items()
        if key.endswith("/cross_modal_registration.json")
    )
    x, y = registration["afm_to_sem"]["anchor_sem_xy_pixels"]
    inclusion = brass_inclusion_mask(se.data, (int(x), int(y)), outline_percentile)
    dist = ndi.distance_transform_edt(~inclusion, sampling=grid.pixel_size_um[::-1])
    cu, zn = (sample[f"eds_{e}_element_map"] for e in ("Cu", "Zn"))
    eds_grid = build_reference_grid(cu)
    ratio = np.divide(
        cu.data, zn.data, out=np.full(cu.shape, np.nan), where=zn.data > 0
    )
    valid = (
        native_membership(dist > 0.5, grid, eds_grid) & np.isfinite(ratio) & (ratio > 0)
    )
    values = np.log(ratio[valid])[:, None]
    model = GaussianMixture(2, n_init=5, random_state=0).fit(values)
    probabilities = model.predict_proba(values)[:, np.argsort(model.means_[:, 0])]
    masks = []
    ratios = []
    cube = sample.spectral_cubes[0]
    cube_grid = grid_from_geometry(cube.geometry, cube.shape[:2])
    k_cu = peak_window(cube.energy_eV / 1000, 8.04)
    k_zn = peak_window(cube.energy_eV / 1000, 8.63)
    for probabilities_i in probabilities.T:
        domain = np.zeros(eds_grid.shape, dtype=bool)
        domain[valid] = probabilities_i >= membership
        mask = native_membership(domain, eds_grid, grid) & (dist > 0.5)
        masks.append(mask)
        interior = ndi.binary_erosion(native_membership(mask, grid, cube_grid))
        labels, _ = ndi.label(interior, structure=np.ones((3, 3)))
        ratios.append(
            np.array(
                [
                    peak_ratio(
                        cube.data[labels == j].sum(axis=0, dtype=float), k_cu, k_zn
                    )[0]
                    for j, n in enumerate(np.bincount(labels.ravel()))
                    if j and n >= 40
                ]
            )
        )
    return BrassDomains(grid, inclusion, (masks[0], masks[1]), (ratios[0], ratios[1]))


@dataclass(frozen=True)
class BrassDip:
    grid: ReferenceGrid
    signal: np.ndarray
    projected_core: np.ndarray
    patch: np.ndarray
    minimum_xy: tuple[int, int]
    distance_um: float


@dataclass(frozen=True)
class BrassHeightProfile:
    columns: np.ndarray
    distance_um: np.ndarray
    core: np.ndarray
    heights_nm: np.ndarray
    core_low_nm: tuple[float, float]
    rim_high_nm: tuple[float, float]


def brass_height_profile(
    sample: Sample, domains: BrassDomains, *, row: int = 220
) -> BrassHeightProfile:
    """Measure a fixed core and rim cut in the authors' aligned AFM passes."""
    first, last = np.flatnonzero(domains.inclusion[row])[[0, -1]]
    cols = np.arange(max(0, first - 32), min(domains.grid.shape[1], last + 33))
    core = domains.inclusion[row, cols]
    rim = ((cols >= first - 10) & (cols < first)) | (
        (cols > last) & (cols <= last + 10)
    )
    shoulders = (cols < first - 12) | (cols > last + 12)
    if shoulders.sum() < 2:
        raise ValueError("Insufficient local baseline support on the selected row")
    design = np.column_stack((cols, np.ones_like(cols)))
    measured = np.stack(
        [
            sample[f"afm_height_{direction}_acquired_feature_aligned_to_sem"].data[
                row, cols
            ]
            * 1000
            for direction in ("trace", "retrace")
        ],
    )
    if not np.isfinite(measured).all():
        raise ValueError("The fixed profile extends outside finite AFM support")
    coeff = np.linalg.lstsq(design[shoulders], measured[:, shoulders].T, rcond=None)[0]
    heights = measured - (design @ coeff).T
    low = np.percentile(heights[:, core], 10, axis=1)
    high = np.percentile(heights[:, rim], 90, axis=1)
    return BrassHeightProfile(
        cols,
        (cols - (first + last) / 2) * domains.grid.pixel_size_um[0],
        core,
        heights,
        (float(low[0]), float(low[1])),
        (float(high[0]), float(high[1])),
    )


def locate_brass_dip(
    channel: Channel,
    inclusion: np.ndarray,
    grid: ReferenceGrid,
    *,
    search_radius_um: float = 4,
    low_percentile: float = 10,
) -> BrassDip:
    """Locate a low native EDS patch independently of the SE-derived outline."""
    native = build_reference_grid(channel)
    core = native_membership(inclusion, grid, native)
    distance = ndi.distance_transform_edt(~core, sampling=native.pixel_size_um[::-1])
    search = distance <= search_radius_um
    filtered = ndi.gaussian_filter(channel.data.astype(float), 0.8)
    y, x = np.unravel_index(
        np.argmin(np.where(search, filtered, np.inf)), filtered.shape
    )
    labels, _ = ndi.label(
        search & (filtered <= np.percentile(filtered[search], low_percentile))
    )
    patch = labels == labels[y, x]
    return BrassDip(
        native, channel.data, core, patch, (int(x), int(y)), float(distance[y, x])
    )


def brass_dip_overlap_counts(
    dip: BrassDip, inclusion: np.ndarray, grid: ReferenceGrid
) -> tuple[int, ...]:
    """Count low-patch overlap at nominal placement and four one-sample offsets."""
    counts = []
    for offset in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        affine = dip.grid.pixel_to_stage_um.copy()
        affine[:2, 2] += affine[:2, :2] @ offset
        shifted = ReferenceGrid(dip.grid.shape, affine, dip.grid.convention)
        mask = native_membership(inclusion, grid, shifted)
        counts.append(int(np.count_nonzero(mask & dip.patch)))
    return tuple(counts)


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


def quantify_low_patches(
    images: dict[str, list[np.ndarray]], cutoff: float, clean: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare independently repeated trace cores and nearby rings on a native grid."""
    adhesion = images["Adhesion (stored)"]
    smoothed = np.stack([ndi.gaussian_filter(a, 2) for a in adhesion])
    middle = np.nanmedian(smoothed, axis=(1, 2), keepdims=True)
    robust_scale = 1.4826 * np.nanmedian(
        np.abs(smoothed - middle), axis=(1, 2), keepdims=True
    )
    low = smoothed < middle - cutoff * robust_scale
    labels, _count = ndi.label(low[0], structure=np.ones((3, 3)))
    accepted = np.zeros(labels.shape, dtype=int)
    patch_values = []
    clean_values = []
    for j, bounds in enumerate(ndi.find_objects(labels), 1):
        region_height = labels.shape[0]
        region_width = labels.shape[1]
        rows, cols = bounds
        if (
            rows.start == 0
            or rows.stop == region_height
            or cols.start == 0
            or cols.stop == region_width
        ):
            continue
        if np.count_nonzero(labels[bounds] == j) < 40:
            continue
        crop = np.s_[
            max(0, rows.start - 13) : rows.stop + 13,
            max(0, cols.start - 13) : cols.stop + 13,
        ]
        patch = labels[crop] == j
        core = ndi.binary_erosion(patch, iterations=2)
        distance = ndi.distance_transform_edt(~patch)
        ring = (
            (distance >= 4)
            & (distance <= 12)
            & ~np.any(low[:, crop[0], crop[1]], axis=0)
        )
        if core.sum() < 12 or ring.sum() < 20 or low[1][crop][core].mean() < 0.5:
            continue
        values = np.array(
            [
                [
                    np.nanmedian(a[crop][core]) - np.nanmedian(a[crop][ring])
                    for a in pair
                ]
                for pair in images.values()
            ]
        )
        if values[0, 1] >= 0:
            continue
        accepted[crop][core] = j
        patch_values.append(values)
        if clean is not None:
            clean_core, clean_ring = core & clean[crop], ring & clean[crop]
            if clean_core.sum() >= 12 and clean_ring.sum() >= 20:
                clean_values.append(
                    [
                        [
                            np.nanmedian(a[crop][clean_core])
                            - np.nanmedian(a[crop][clean_ring])
                            for a in pair
                        ]
                        for pair in images.values()
                    ]
                )
    shape = (-1, len(images), 2)
    return (
        accepted,
        np.asarray(patch_values).reshape(shape),
        np.asarray(clean_values).reshape(shape),
    )


@dataclass(frozen=True)
class PolymerPatches:
    adhesion: tuple[np.ndarray, np.ndarray]
    grid: ReferenceGrid
    cores: np.ndarray
    contrasts: dict[str, np.ndarray]
    error_filtered_contrasts: dict[str, np.ndarray]


def measure_polymer_patches(
    sample: Sample, area: str, *, cutoff: float = 2.5
) -> PolymerPatches:
    """Find repeatable adhesion patches and quantify other FIRE signals there."""
    prefix = f"{area}_area/SEM_BSD_AFM/"

    def pair(name: str) -> list[Channel]:
        return [
            sample[f"{prefix}{name}_{direction}"] for direction in ("trace", "retrace")
        ]

    adhesion = pair("fire_adhesion")
    reference = build_reference_grid(adhesion[0])
    stiffness = pair("fire_stiffness")
    images = {
        "Adhesion (stored)": [row_center(c.data) for c in adhesion],
        "Stiffness (stored)": [row_center(c.data) for c in stiffness],
    }
    clean = None
    if area == "fine":
        height = pair("fire_topography")
        error = pair("fire_error")
        images["FIRE height (nm)"] = [c.data * 1000 for c in height]
        errors = [np.abs(row_center(c.data)) for c in error]
        clean = (errors[0] <= np.nanpercentile(errors[0], 95)) & (
            errors[1] <= np.nanpercentile(errors[1], 95)
        )
        contact_channels = [*adhesion, *stiffness, *height, *error]
    else:
        contact_channels = [*adhesion, *stiffness]
    for channel in contact_channels:
        grid = build_reference_grid(channel)
        if grid.shape != reference.shape or not np.allclose(
            grid.pixel_to_stage_um, reference.pixel_to_stage_um
        ):
            raise ValueError(f"{channel.key} does not share the FIRE reference grid")
    cores, contrasts, filtered = quantify_low_patches(images, cutoff, clean)
    return PolymerPatches(
        (images["Adhesion (stored)"][0], images["Adhesion (stored)"][1]),
        reference,
        cores,
        {name: contrasts[:, i, :] for i, name in enumerate(images)},
        {name: filtered[:, i, :] for i, name in enumerate(images)},
    )
