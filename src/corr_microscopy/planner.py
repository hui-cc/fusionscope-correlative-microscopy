"""Target evidence on native grids and decision rules for survey follow-up."""

import numpy as np

from .registration import ReferenceGrid


def native_membership(
    mask: np.ndarray, survey: ReferenceGrid, native: ReferenceGrid
) -> np.ndarray:
    """Select native pixel centres inside the segmented survey footprint."""
    if mask.shape != survey.shape:
        raise ValueError("Mask must match survey grid")
    rows, cols = np.indices(native.shape)
    points = np.column_stack((cols.ravel(), rows.ravel()))
    x, y = np.floor(survey.to_pixel(native.to_stage(points)) + 0.5).astype(int).T
    valid = (x >= 0) & (y >= 0) & (x < survey.shape[1]) & (y < survey.shape[0])
    selected = np.zeros(x.size, dtype=bool)
    selected[valid] = mask[y[valid], x[valid]]
    return selected.reshape(native.shape)


def follow_up(
    afm_fraction: float, eds_centres: int | None, *, has_cube: bool
) -> tuple[str, str]:
    """Triage by measurement coverage. Thresholds are screening heuristics."""
    if not 0 <= afm_fraction <= 1 or (eds_centres is not None and eds_centres < 0):
        raise ValueError("Invalid coverage")
    if afm_fraction < 0.8:
        return (
            "High",
            "Acquire an AFM line across the target and adjacent matrix to test for relief.",
        )
    if eds_centres is None or eds_centres < 4:
        return (
            "High",
            "Target the feature and adjacent matrix with finer spatially resolved chemical analysis.",
        )
    if has_cube:
        return (
            "Review first",
            "Compare feature and local matrix spectra in the existing cube before scheduling acquisition.",
        )
    return (
        "Conditional",
        "If elemental identity matters, collect paired target and matrix spectra.",
    )
