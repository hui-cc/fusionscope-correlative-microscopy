"""Mechanical phase differentiation and independent electron-defined sites in PS/LDPE."""

from typing import NamedTuple

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import match_template
from skimage.filters import threshold_otsu

from .io import Channel, Sample
from .registration import resample_channel


class Site(NamedTuple):
    cyan: np.ndarray
    orange: np.ndarray
    distance_px: np.ndarray


def electron_fields(sample: Sample) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return mean BSD and SE on each nominal FIRE grid for this dataset."""
    fields = {}
    for area, se_key in (("fine", "sem_se_7p5kV"), ("broad", "sem_se_broad")):
        ref = sample[f"{area}_area/SEM_BSD_AFM/fire_adhesion_trace"]
        quads = sample.select("bsd_quadrant", area=area + "_area")
        if len(quads) != 4:
            raise ValueError(f"Expected four BSD quadrants in {area}")
        mean_bsd = np.mean([resample_channel(ch, ref).data for ch in quads], axis=0)
        fields[area] = (mean_bsd, resample_channel(sample[se_key], ref).data)
    return fields


def _edge(a):
    g = ndi.gaussian_gradient_magnitude(a.astype(float), 3)
    return np.minimum(g, np.percentile(g, 98))


def register(em: np.ndarray, pair: np.ndarray):
    """Fit trace edges and check retrace edges outside the central template."""
    if em.shape != (500, 500) or pair.shape != (2, 500, 500):
        raise ValueError("Expected the supplied 500 × 500 polymer rasters")
    if not np.isfinite(em).all() or not np.isfinite(pair).all():
        raise ValueError("Template matching needs finite input images")
    fixed = _edge(em)
    scores = match_template(_edge(pair[0]), fixed[100:400, 100:400])
    shift = np.array(np.unravel_index(scores.argmax(), scores.shape)) - 100

    def move(z):
        return ndi.shift(z.astype(float), -shift, order=0, cval=np.nan)

    test = _edge(pair[1])
    shifted = move(test)
    valid = np.isfinite(shifted)
    valid[95:405, 95:405] = False
    r = [np.corrcoef(fixed[valid], z[valid])[0, 1] for z in (test, shifted)]
    return np.stack([move(z) for z in pair]), shift, r


def fine_sites(
    em: np.ndarray, support: np.ndarray, percentile: float = 10
) -> list[Site]:
    """Pair each dark BSD core with a ring excluding other dark pixels."""
    smooth = ndi.gaussian_filter(em, 2)
    dark = smooth < np.percentile(smooth, percentile)
    labels, n = ndi.label(dark)
    sites = []
    for lab in range(1, n + 1):
        obj = labels == lab
        if not 200 <= obj.sum() <= 1400:
            continue
        y, x = np.where(obj)
        if min(x.min(), y.min(), 499 - x.max(), 499 - y.max()) < 15:
            continue
        inside = ndi.distance_transform_edt(obj)
        outside = ndi.distance_transform_edt(~obj)
        core = inside >= 5
        ring = (outside >= 6) & (outside <= 13) & ~dark
        if core.sum() >= 40 and support[core | ring].all():
            sites.append(Site(core, ring, outside - inside))
    return sites


def broad_sites() -> list[Site]:
    """Sample opposite sides of the manually traced Broad SE boundary."""
    # Two hand-traced segments of the visible SE interface in (column, row).
    y, x = np.indices((500, 500))
    sites = []
    for x0, y0, x1, y1, n in [(155, 211, 239, 351, 6), (252, 360, 333, 337, 3)]:
        length = np.hypot(x1 - x0, y1 - y0)
        u, v = (x1 - x0) / length, (y1 - y0) / length
        along = (x - x0) * u + (y - y0) * v
        normal = (x - x0) * v - (y - y0) * u
        for midpoint in (np.arange(n) + 0.5) * length / n:
            strip = abs(along - midpoint) <= 8
            sites.append(
                Site(
                    strip & (normal <= -9) & (normal >= -20),
                    strip & (normal >= 9) & (normal <= 20),
                    np.where(strip, normal, np.nan),
                )
            )
    return sites


def differences(pair: np.ndarray, sites: list[Site]) -> np.ndarray:
    """Return site-by-pass median differences, orange minus cyan."""
    return np.array(
        [[np.nanmedian(z[b]) - np.nanmedian(z[a]) for z in pair] for a, b, _ in sites]
    )


def step_test(pair: np.ndarray, sites: list[Site]) -> np.ndarray:
    """Estimate local steps after fitting one shared slope per pair and pass."""
    estimates = []
    for a, b, _ in sites:
        y, x = np.where(a | b)
        design = np.column_stack([np.ones(len(x)), x - x.mean(), y - y.mean(), b[y, x]])
        estimates.append(
            [np.linalg.lstsq(design, z[y, x], rcond=None)[0][-1] for z in pair]
        )
    return np.array(estimates)


def probe_maps(sample: Sample, references: dict):
    """Align the available probe pairs and retain offsets and held-out correlations."""
    aligned, checks = {}, {}
    for area, (bsd, se) in references.items():
        aligned[area] = {}
        for key in (
            "fire_adhesion",
            "fire_stiffness",
            "afm_topography",
            "fire_topography",
        ):
            if key == "fire_topography" and area == "broad":
                continue
            pair = np.array(
                [
                    sample[f"{area}_area/SEM_BSD_AFM/{key}_{direction}"].data
                    for direction in ("trace", "retrace")
                ],
                float,
            )
            if "topography" in key:
                pair *= 1000
            data, shift, r = register(bsd if area == "fine" else se, pair)
            aligned[area][key] = data
            checks[area, key] = (shift, r)
    return aligned, checks


def supported_sites(
    candidates: dict[str, list[Site]], aligned: dict
) -> dict[str, list[Site]]:
    """Keep whole pairs inside every probe scan with clearance for shift tests."""
    result = {}
    for area, regions in candidates.items():
        valid = np.isfinite(np.stack(list(aligned[area].values()))).all((0, 1))
        support = ndi.binary_erosion(valid, iterations=6)
        result[area] = [
            site for site in regions if support[site.cyan | site.orange].all()
        ]
    return result


def classify_stiffness(
    pair: list[Channel], sigma: float = 3
) -> tuple[np.ndarray, float, list[np.ndarray], list[float]]:
    """Label repeatable low (1) and high (2) responses, leaving disagreement at zero."""
    if len(pair) != 2 or pair[0].shape != pair[1].shape:
        raise ValueError("Expected trace and retrace on matching rasters")
    filtered = [ndi.gaussian_filter(ch.data.astype(float), sigma) for ch in pair]
    if any(not np.isfinite(z).all() or np.ptp(z) == 0 for z in filtered):
        raise ValueError("Both stiffness passes need finite, varying signals.")
    thresholds = [threshold_otsu(z) for z in filtered]
    low, reverse = [z < t for z, t in zip(filtered, thresholds)]
    labels = np.where(low == reverse, np.where(low, 1, 2), 0)
    iou = np.count_nonzero(low & reverse) / np.count_nonzero(low | reverse)
    return labels, iou, filtered, thresholds
