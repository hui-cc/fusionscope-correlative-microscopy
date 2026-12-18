"""Screen co-registered survey channels for local bright or dark features."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops


@dataclass(frozen=True)
class Candidate:
    label: int
    xy: tuple[int, int]
    area_px: int
    driver: str
    score: float


def detect_candidates(
    channels: dict[str, np.ndarray], *, threshold: float = 4, min_pixels: int = 50
) -> tuple[np.ndarray, list[Candidate]]:
    """Rank connected excursions by median local contrast in robust noise units.

    At native survey resolution, 2-pixel smoothing suppresses isolated noise
    and a 20-pixel Gaussian estimates the surrounding background. Touching
    excursions are grouped. Border components lack a complete neighbourhood.
    """
    if not channels or threshold <= 0 or min_pixels < 1:
        raise ValueError("Supply survey channels and positive detection thresholds")
    scores = {}
    shape = np.shape(next(iter(channels.values())))
    for name, image in channels.items():
        image = np.asarray(image, dtype=float)
        if image.ndim != 2 or image.shape != shape:
            raise ValueError("Survey channels must share a 2D grid")
        valid = np.isfinite(image)
        if not valid.any():
            continue
        # Extend nearest observed values for filtering only.
        if not valid.all():
            indices = ndi.distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
            image = image[tuple(indices)]
        residual = ndi.gaussian_filter(image, 2) - ndi.gaussian_filter(image, 20)
        residual -= np.median(residual[valid])
        scale = 1.4826 * np.median(np.abs(residual[valid]))
        floor = np.finfo(float).eps * max(1, np.abs(image).max())
        scores[name] = np.where(valid, np.abs(residual) / max(scale, floor), 0)
    if not scores:
        return np.zeros(shape, dtype=int), []
    peak = np.maximum.reduce(list(scores.values()))
    labels, _ = ndi.label(peak >= threshold, structure=np.ones((3, 3)))
    retained = np.zeros_like(labels)
    candidates = []
    for region in regionprops(labels):
        y0, x0, y1, x1 = region.bbox
        if region.area < min_pixels or min(y0, x0, shape[0] - y1, shape[1] - x1) < 2:
            continue
        rows, cols = region.coords.T
        # An interior target remains on the feature even for concave regions.
        index = np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2)
        contrasts = {
            name: float(np.median(s[rows, cols])) for name, s in scores.items()
        }
        driver = max(contrasts, key=contrasts.get)
        retained[rows, cols] = region.label
        candidates.append(
            Candidate(
                region.label,
                (int(cols[index]), int(rows[index])),
                int(region.area),
                driver,
                contrasts[driver],
            )
        )
    return retained, sorted(candidates, key=lambda item: (-item.score, item.label))
