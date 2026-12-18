"""Four-quadrant BSD contrast, surface integration and spatial AFM validation.

X increases with image columns and Y with rows; spacing is in micrometres on
the physical reference raster. Detector differences are relative slope proxies,
not calibrated surface normals. Height calibration and orientation use training
pixels only. Benchmarks report untouched spatial test regions and residual maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Literal

import numpy as np
from scipy import fft, ndimage

from corr_microscopy.io import Array, Channel, Sample
from corr_microscopy.registration import (
    ReferenceGrid,
    build_reference_grid,
    resample_channel,
)


def _readonly(array: Array) -> Array:
    result = np.asarray(array)
    result.flags.writeable = False
    return result


def _matching_arrays(*arrays: Array) -> tuple[Array, ...]:
    converted = tuple(np.asarray(a, dtype=float) for a in arrays)
    if not converted or converted[0].ndim != 2 or min(converted[0].shape) < 3:
        raise ValueError("Images must be 2D with at least three pixels per dimension")
    if any(a.shape != converted[0].shape for a in converted):
        raise ValueError("Images must have matching shapes")
    return converted


def _mask(mask: Array | None, shape: tuple[int, int]) -> Array:
    if mask is None:
        return np.ones(shape, dtype=bool)
    array = np.asarray(mask)
    if array.shape != shape:
        raise ValueError("Mask shape must match the image")
    return np.isfinite(array) & (array != 0)


def _spacing(pixel_size_um: tuple[float, float]) -> tuple[float, float]:
    if (
        len(pixel_size_um) != 2
        or not np.isfinite(pixel_size_um).all()
        or min(pixel_size_um) <= 0
    ):
        raise ValueError("Pixel sizes (dx, dy) must be finite and positive")
    return float(pixel_size_um[0]), float(pixel_size_um[1])


@dataclass(frozen=True)
class BSDContrast:
    composition_sum: Array = field(repr=False)
    composition_mean: Array = field(repr=False)
    slope_x: Array = field(repr=False)
    slope_y: Array = field(repr=False)
    valid_mask: Array = field(repr=False)


def separate_bsd_contrast(
    quadrants: dict[str, Array],
    *,
    normalize: bool = True,
    valid_mask: Array | None = None,
    denominator_epsilon: float = 1e-12,
) -> BSDContrast:
    """Sum/mean and opposing-half detector differences for NE/NW/SE/SW.

    X = (NE+SE)-(NW+SW); Y = (SE+SW)-(NE+NW), divided by the sum
    when normalized. This first-order contrast model reduces common brightness
    in directional differences; the sum is compositional contrast evidence,
    not a calibrated chemistry or concentration measurement.
    """
    if set(quadrants) != {"NE", "NW", "SE", "SW"}:
        raise ValueError("Exactly NE, NW, SE and SW quadrant arrays are required")
    if not np.isfinite(denominator_epsilon) or denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive and finite")
    ne, nw, se, sw = _matching_arrays(*(quadrants[q] for q in ("NE", "NW", "SE", "SW")))
    valid = _mask(valid_mask, ne.shape) & np.isfinite(np.stack((ne, nw, se, sw))).all(
        axis=0
    )
    total = ne + nw + se + sw
    if normalize:
        valid &= np.abs(total) > denominator_epsilon
    p, q = (ne + se) - (nw + sw), (se + sw) - (ne + nw)
    if normalize:
        p = np.divide(p, total, out=np.full_like(total, np.nan), where=valid)
        q = np.divide(q, total, out=np.full_like(total, np.nan), where=valid)
    outputs = [np.where(valid, a, np.nan) for a in (total, total / 4, p, q)]
    return BSDContrast(*(_readonly(a) for a in outputs), _readonly(valid))


@dataclass(frozen=True)
class SpatialSplit:
    train_mask: Array = field(repr=False)
    test_mask: Array = field(repr=False)
    axis: Literal["x", "y"]
    cut_pixel: int
    gap_pixels: int


def spatial_train_test_split(
    valid_mask: Array,
    *,
    train_fraction: float = 0.6,
    gap_pixels: int = 10,
    axis: Literal["x", "y"] = "x",
) -> SpatialSplit:
    """Contiguous left/right or top/bottom split with an excluded spatial buffer.

    The cut spans the valid footprint bounding box; empty pixels outside that
    footprint are excluded. This is a fixed holdout, never random pixel CV.
    """
    raw_mask = np.asarray(valid_mask)
    if raw_mask.ndim != 2:
        raise ValueError("A spatial split needs a nonempty 2D valid mask")
    valid = _mask(raw_mask, raw_mask.shape)
    if not valid.any():
        raise ValueError("A spatial split needs a nonempty 2D valid mask")
    if not 0 < train_fraction < 1 or gap_pixels < 0 or int(gap_pixels) != gap_pixels:
        raise ValueError("Invalid spatial split fraction or gap")
    if axis not in {"x", "y"}:
        raise ValueError("Split axis must be x or y")
    dimension = 1 if axis == "x" else 0
    coordinates = np.nonzero(valid)[dimension]
    low, high = int(coordinates.min()), int(coordinates.max()) + 1
    cut = low + int((high - low) * train_fraction)
    coordinate = np.indices(valid.shape, sparse=True)[dimension]
    train = valid & (coordinate < cut)
    test = valid & (coordinate >= cut + gap_pixels)
    if train.sum() < 4 or test.sum() < 4:
        raise ValueError(
            "Insufficient training or test support after the spatial buffer"
        )
    return SpatialSplit(_readonly(train), _readonly(test), axis, cut, gap_pixels)


def _pearson(a: Array, b: Array) -> float:
    if len(a) < 2:
        return float("nan")
    a, b = a - np.mean(a), b - np.mean(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return (
        float(np.clip(np.dot(a, b) / denominator, -1, 1))
        if denominator > 0
        else float("nan")
    )


@dataclass(frozen=True)
class SlopeOrientation:
    swap_axes: bool = False
    sign_x: int = 1
    sign_y: int = 1
    training_score: float = float("nan")
    runner_up_score: float = float("nan")
    training_pixels: int = 0
    confident: bool = False

    def apply(self, slope_x: Array, slope_y: Array) -> tuple[Array, Array]:
        p, q = _matching_arrays(slope_x, slope_y)
        p, q = (q, p) if self.swap_axes else (p, q)
        return self.sign_x * p, self.sign_y * q


def orient_slopes(
    slope_x: Array,
    slope_y: Array,
    reference_height: Array,
    pixel_size_um: tuple[float, float],
    train_mask: Array,
    *,
    minimum_score: float = 0.1,
    minimum_margin: float = 0.01,
) -> SlopeOrientation:
    """Choose among eight signed axis conventions using *training* gradients.

    Training support is eroded so finite differences cannot see held-out truth.
    Weak/flat evidence returns an explicit unconfident orientation, not a claim
    that the instrument detector convention has been independently established.
    """
    p, q, height = _matching_arrays(slope_x, slope_y, reference_height)
    dx, dy = _spacing(pixel_size_um)
    if (
        not np.isfinite((minimum_score, minimum_margin)).all()
        or not -1 <= minimum_score <= 1
        or minimum_margin < 0
    ):
        raise ValueError("Invalid orientation score or margin threshold")
    train = _mask(train_mask, p.shape) & np.isfinite(height)
    # Remove test values before computing derivatives, not merely after scoring.
    gy, gx = np.gradient(np.where(train, height, np.nan), dy, dx)
    valid = (
        ndimage.binary_erosion(train, border_value=0) & np.isfinite(p) & np.isfinite(q)
    )
    valid &= np.isfinite(gx) & np.isfinite(gy)
    count = int(valid.sum())
    if count < 8:
        return SlopeOrientation(training_pixels=count)
    correlations = (
        (_pearson(p[valid], gx[valid]), _pearson(q[valid], gy[valid])),
        (_pearson(q[valid], gx[valid]), _pearson(p[valid], gy[valid])),
    )
    candidates = []
    for swap, sx, sy in product((False, True), (1, -1), (1, -1)):
        cx, cy = correlations[int(swap)]
        scores = (sx * cx, sy * cy)
        score = float(np.mean(scores)) if np.isfinite(scores).all() else -np.inf
        candidates.append((score, swap, sx, sy))
    candidates.sort(key=lambda c: c[0], reverse=True)
    best, second = candidates[:2]
    if not np.isfinite(best[0]):
        return SlopeOrientation(training_pixels=count)
    return SlopeOrientation(
        best[1],
        best[2],
        best[3],
        best[0],
        second[0],
        count,
        best[0] >= minimum_score and best[0] - second[0] >= minimum_margin,
    )


@dataclass(frozen=True)
class IntegratedSurface:
    height: Array = field(repr=False)
    valid_mask: Array = field(repr=False)
    filled_fraction: float
    boundary: Literal["periodic", "reflect"]


def integrate_frankot_chellappa(
    slope_x: Array,
    slope_y: Array,
    pixel_size_um: tuple[float, float] = (1, 1),
    *,
    valid_mask: Array | None = None,
    boundary: Literal["periodic", "reflect"] = "reflect",
    regularization: float = 0,
    preserve_mean_slopes: bool = True,
) -> IntegratedSurface:
    """Least-squares Fourier integration via scipy.fft, with zero-mean gauge.

    Frequencies use radians per µm. Missing slopes are nearest-filled *only for
    integration*, and returned height remains NaN outside original support.
    Filling and boundary assumptions can affect valid pixels near gaps. Odd/even
    gradient reflection reduces periodic seams; periodic mode suits periodic
    surfaces. An optional mean-slope plane restores tilt that FFT's DC cannot
    determine. Slopes must be calibrated for the height to have physical µm units.
    """
    p, q = _matching_arrays(slope_x, slope_y)
    dx, dy = _spacing(pixel_size_um)
    if boundary not in {"periodic", "reflect"}:
        raise ValueError("Boundary must be periodic or reflect")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")
    valid = _mask(valid_mask, p.shape) & np.isfinite(p) & np.isfinite(q)
    if valid.sum() < 4:
        raise ValueError("At least four valid slope pixels are required")
    if valid.all():
        pf, qf = p.copy(), q.copy()
    else:
        indices = ndimage.distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        pf, qf = p[tuple(indices)], q[tuple(indices)]
    mean_p, mean_q = (
        (float(np.mean(pf)), float(np.mean(qf))) if preserve_mean_slopes else (0.0, 0.0)
    )
    pf, qf = pf - mean_p, qf - mean_q
    rows, cols = p.shape
    if boundary == "reflect":
        pf = np.concatenate((pf, -pf[:, ::-1]), axis=1)
        qf = np.concatenate((qf, qf[:, ::-1]), axis=1)
        pf = np.concatenate((pf, pf[::-1]), axis=0)
        qf = np.concatenate((qf, -qf[::-1]), axis=0)
    kx = 2 * np.pi * fft.fftfreq(pf.shape[1], d=dx)[None, :]
    ky = 2 * np.pi * fft.fftfreq(pf.shape[0], d=dy)[:, None]
    denominator = kx**2 + ky**2 + regularization
    denominator[0, 0] = 1
    spectrum = (-1j * kx * fft.fft2(pf) - 1j * ky * fft.fft2(qf)) / denominator
    spectrum[0, 0] = 0
    height = fft.ifft2(spectrum).real[:rows, :cols]
    y, x = np.indices(p.shape)
    height += mean_p * dx * (x - (cols - 1) / 2) + mean_q * dy * (y - (rows - 1) / 2)
    height -= np.mean(height[valid])
    height[~valid] = np.nan
    return IntegratedSurface(
        _readonly(height), _readonly(valid), float(1 - valid.mean()), boundary
    )


@dataclass(frozen=True)
class HeightMetrics:
    rmse: float
    mae: float
    pearson: float
    pixels: int


def height_metrics(
    prediction: Array, reference: Array, mask: Array | None = None
) -> HeightMetrics:
    prediction, reference = _matching_arrays(prediction, reference)
    valid = (
        _mask(mask, prediction.shape) & np.isfinite(prediction) & np.isfinite(reference)
    )
    if not valid.any():
        return HeightMetrics(float("nan"), float("nan"), float("nan"), 0)
    predicted, actual = prediction[valid], reference[valid]
    error = predicted - actual
    return HeightMetrics(
        float(np.sqrt(np.mean(error**2))),
        float(np.mean(np.abs(error))),
        _pearson(predicted, actual),
        int(valid.sum()),
    )


@dataclass(frozen=True)
class HeightModel:
    feature_names: tuple[str, ...]
    coefficients: Array = field(repr=False)
    intercept: float
    ridge_alpha: float
    fit_pixels: int

    def predict(self, features: dict[str, Array]) -> Array:
        arrays = _matching_arrays(*(features[k] for k in self.feature_names))
        valid = np.isfinite(np.stack(arrays)).all(axis=0)
        prediction = np.full(arrays[0].shape, self.intercept, dtype=float)
        for coefficient, array in zip(self.coefficients, arrays):
            prediction += coefficient * array
        prediction[~valid] = np.nan
        return _readonly(prediction)


def fit_height_model(
    features: dict[str, Array],
    reference_height: Array,
    train_mask: Array,
    *,
    ridge_alpha: float = 1.0,
    max_fit_pixels: int = 100_000,
) -> HeightModel:
    """Train-only standardized linear/ridge regression with an unpenalized offset.

    Hyperparameters are fixed by the caller, not selected against reported test
    pixels. Deterministic training-only subsampling caps memory for large scans.
    """
    if (
        not features
        or not np.isfinite(ridge_alpha)
        or ridge_alpha < 0
        or max_fit_pixels < 4
    ):
        raise ValueError(
            "Features, nonnegative ridge alpha and >=4 fit pixels are required"
        )
    names = tuple(features)
    arrays = _matching_arrays(*(features[k] for k in names), reference_height)
    valid = _mask(train_mask, arrays[0].shape) & np.isfinite(np.stack(arrays)).all(
        axis=0
    )
    indices = np.flatnonzero(valid)
    if len(indices) < max(4, len(names) + 1):
        raise ValueError("Insufficient finite training pixels for calibration")
    if len(indices) > max_fit_pixels:
        indices = indices[np.linspace(0, len(indices) - 1, max_fit_pixels, dtype=int)]
    x = np.column_stack([a.ravel()[indices] for a in arrays[:-1]])
    y = arrays[-1].ravel()[indices]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    standardized = (x - mean) / scale
    if ridge_alpha:
        coefficients = np.linalg.solve(
            standardized.T @ standardized + ridge_alpha * np.eye(len(names)),
            standardized.T @ (y - y.mean()),
        )
    else:
        coefficients = np.linalg.lstsq(standardized, y - y.mean(), rcond=None)[0]
    coefficients /= scale
    intercept = float(y.mean() - mean @ coefficients)
    return HeightModel(
        names, _readonly(coefficients), intercept, ridge_alpha, len(indices)
    )


@dataclass(frozen=True)
class HeightBenchmark:
    reference_key: str
    status: Literal["ok", "insufficient_support"]
    test_metrics: HeightMetrics
    train_metrics: HeightMetrics
    baseline_test_metrics: HeightMetrics
    prediction: Array = field(repr=False)
    residual_map: Array = field(repr=False)
    test_mask: Array = field(repr=False)
    model: HeightModel | None = None
    calibration_reference_key: str | None = None
    gauge_offset: float = 0.0


def benchmark_height(
    relative_height: Array,
    reference_height: Array,
    split: SpatialSplit,
    *,
    reference_key: str = "reference",
    calibrate: bool = True,
    extra_features: dict[str, Array] | None = None,
    ridge_alpha: float = 1.0,
    fitted_model: HeightModel | None = None,
    fitted_reference_key: str | None = None,
) -> HeightBenchmark:
    """Fit on train only; return physical-reference-unit metrics and test residuals.

    The baseline removes a training-only height offset and leaves slope scale
    uncalibrated. With calibration, linear/ridge predictions have the reference
    height units. Residual sign is prediction minus reference; non-test pixels
    stay NaN, including the spatial buffer. No test-side offset/scale fitting.
    A supplied fitted_model is reused without retraining; only its height gauge
    is matched on training pixels when comparing a different saved reference.
    """
    height, truth = _matching_arrays(relative_height, reference_height)
    features = {"height": height}
    if extra_features:
        if "height" in extra_features:
            raise ValueError("Extra features must not replace the height feature")
        features.update(extra_features)
    arrays = _matching_arrays(*(features.values()), truth)
    common = np.isfinite(np.stack(arrays)).all(axis=0)
    train = _mask(split.train_mask, height.shape) & common
    test = _mask(split.test_mask, height.shape) & common
    if np.any(split.train_mask & split.test_mask):
        raise ValueError("Training and test masks must not overlap")
    if train.sum() < max(4, len(features) + 1) or test.sum() < 4:
        missing = np.full(height.shape, np.nan)
        empty_metrics = height_metrics(missing, truth)
        return HeightBenchmark(
            reference_key,
            "insufficient_support",
            empty_metrics,
            empty_metrics,
            empty_metrics,
            _readonly(missing),
            _readonly(missing.copy()),
            _readonly(test),
        )
    offset = float(np.mean(truth[train] - height[train]))
    baseline = height + offset
    model = fitted_model
    if model is None and calibrate:
        model = fit_height_model(features, truth, train, ridge_alpha=ridge_alpha)
    prediction = model.predict(features) if model else _readonly(baseline)
    gauge_offset = offset if model is None else 0.0
    if fitted_model is not None:
        # A saved BSD reconstruction can use a different height origin. Preserve
        # the AFM-trained scale/model and adjust only this training-region gauge.
        gauge_offset = float(np.mean(truth[train] - prediction[train]))
        prediction = _readonly(prediction + gauge_offset)
    residual = np.full(height.shape, np.nan)
    residual[test] = prediction[test] - truth[test]
    return HeightBenchmark(
        reference_key,
        "ok",
        height_metrics(prediction, truth, test),
        height_metrics(prediction, truth, train),
        height_metrics(baseline, truth, test),
        prediction,
        _readonly(residual),
        _readonly(test),
        model,
        (fitted_reference_key or reference_key) if model else None,
        gauge_offset,
    )


@dataclass(frozen=True)
class SampleReconstruction:
    sample_name: str
    area: str
    status: Literal["ok", "no_bsd", "insufficient_support"]
    notes: tuple[str, ...]
    grid: ReferenceGrid | None = None
    contrast: BSDContrast | None = field(default=None, repr=False)
    orientation: SlopeOrientation | None = None
    surface: IntegratedSurface | None = field(default=None, repr=False)
    benchmarks: dict[str, HeightBenchmark] = field(default_factory=dict, repr=False)
    composition_correlations: dict[str, float] = field(default_factory=dict)
    afm_reference_key: str | None = None
    fallback_afm: Channel | None = field(default=None, repr=False)
    split: SpatialSplit | None = field(default=None, repr=False)
    orientation_reference_key: str | None = None

    @property
    def calibrated_height_um(self) -> Array | None:
        benchmark = self.benchmarks.get(self.afm_reference_key)
        return (
            benchmark.prediction if benchmark and benchmark.model is not None else None
        )

    @property
    def best_available_height(self) -> Array | None:
        """Calibrated AFM prediction, relative BSD height, or explicit AFM fallback."""
        calibrated = self.calibrated_height_um
        if calibrated is not None:
            return calibrated
        if self.surface is not None:
            return self.surface.height
        return self.fallback_afm.data if self.fallback_afm else None


def _afm_rank(channel: Channel) -> tuple[bool, bool, bool, str]:
    name = channel.path.stem
    return (
        channel.aligned_to == "SEM",
        "processed" in name,
        "_trace" in name and "_retrace" not in name,
        name,
    )


def reconstruct_sample(
    sample: Sample,
    *,
    area: str | None = None,
    shape_yx: tuple[int, int] | None = None,
    calibrate: bool = True,
    refinement_features: bool = False,
    ridge_alpha: float = 1.0,
    train_fraction: float = 0.6,
    gap_pixels: int = 10,
    split_axis: Literal["x", "y"] = "x",
    boundary: Literal["periodic", "reflect"] = "reflect",
    orientation_reference: Literal["auto", "afm", "saved_bsd"] = "auto",
) -> SampleReconstruction:
    """Reconstruct one scan field and evaluate against AFM/saved BSD heights.

    Brass prefers the authors' feature-aligned processed AFM trace; polymer uses
    coordinate-resampled processed AFM (nominal registration). Every orientation
    decision/model fit uses the same fixed spatial training support. Automatic
    orientation picks the strongest training-only gradient evidence among
    AFM and saved BSD heights; orientation_reference can restrict that choice.
    Additional ridge features are composition and the two BSD slope proxies;
    target heights/gradients are never model input features. Saved BSD benchmarks
    reuse the primary model and only adjust their training-region height offset.
    Raw all-NaN exports are reported as insufficient_support, never imputed as
    targets. Wire returns no_bsd plus an AFM fallback without raising an error.
    """
    if not 0 < train_fraction < 1 or gap_pixels < 0 or int(gap_pixels) != gap_pixels:
        raise ValueError("Invalid spatial split fraction or gap")
    if split_axis not in {"x", "y"} or boundary not in {"periodic", "reflect"}:
        raise ValueError("Invalid split axis or integration boundary")
    if orientation_reference not in {"auto", "afm", "saved_bsd"}:
        raise ValueError("Invalid orientation reference choice")
    if not np.isfinite(ridge_alpha) or ridge_alpha < 0:
        raise ValueError("ridge_alpha must be finite and nonnegative")
    chosen_area = area or ("fine_area" if sample.name == "polymer" else "main")
    groups = {
        q: tuple(c for c in sample.bsd_quadrants.get(q, ()) if c.area == chosen_area)
        for q in ("NE", "NW", "SE", "SW")
    }
    if any(len(channels) != 1 for channels in groups.values()):
        fallback = next(
            (c for c in sample.afm_topography if c.area == "60um"),
            sample.afm_topography[0] if sample.afm_topography else None,
        )
        return SampleReconstruction(
            sample.name,
            chosen_area,
            "no_bsd",
            (
                "A complete, unambiguous four-quadrant BSD field is unavailable; AFM fallback exposed.",
            ),
            fallback_afm=fallback,
        )
    reference = groups["NE"][0]
    grid = build_reference_grid(reference, shape_yx)
    quadrants = {
        q: resample_channel(channels[0], grid).data for q, channels in groups.items()
    }
    contrast = separate_bsd_contrast(quadrants)
    if contrast.valid_mask.sum() < 16:
        return SampleReconstruction(
            sample.name,
            chosen_area,
            "insufficient_support",
            ("Too few valid quadrant pixels.",),
            grid,
            contrast,
        )
    afms = sorted(
        (c for c in sample.afm_topography if c.area == chosen_area),
        key=_afm_rank,
        reverse=True,
    )
    saved = [c for c in sample.bsd_reconstructions if c.area == chosen_area]
    height_references: dict[str, Array] = {}
    afm_key = None
    for channel in afms:
        data = resample_channel(channel, grid).data
        if (np.isfinite(data) & contrast.valid_mask).sum() >= 16:
            height_references[channel.key] = data
            afm_key = channel.key
            break
    compositions = {}
    for channel in saved:
        data = resample_channel(channel, grid).data
        if "composition" in channel.path.stem:
            common = contrast.valid_mask & np.isfinite(data)
            compositions[channel.key] = _pearson(
                contrast.composition_mean[common], data[common]
            )
        elif "height" in channel.path.stem:
            height_references[channel.key] = data
    notes = [
        "Relative detector slopes; Fourier height is uncalibrated until fitted to a height reference.",
        "Saved AFM registration is fixed before the split; spatial holdout measures this field only, not transfer to unseen samples.",
        "Missing slopes are filled only for FFT integration; boundaries/gaps can influence valid regions.",
    ]
    primary_key = next(
        (
            k
            for k, image in height_references.items()
            if (contrast.valid_mask & np.isfinite(image)).sum() >= 16
        ),
        None,
    )
    orientation = SlopeOrientation()
    orientation_key = None
    split = None
    if primary_key is not None:
        truth = height_references[primary_key]
        try:
            split = spatial_train_test_split(
                contrast.valid_mask & np.isfinite(truth),
                train_fraction=train_fraction,
                gap_pixels=gap_pixels,
                axis=split_axis,
            )
        except ValueError as error:
            notes.append(f"Cannot form a spatial holdout: {error}")
        if split:
            for key, candidate_height in height_references.items():
                if orientation_reference == "afm" and key != afm_key:
                    continue
                if orientation_reference == "saved_bsd" and key == afm_key:
                    continue
                candidate = orient_slopes(
                    contrast.slope_x,
                    contrast.slope_y,
                    candidate_height,
                    grid.pixel_size_um,
                    split.train_mask,
                )
                score, current = candidate.training_score, orientation.training_score
                if np.isfinite(score) and (
                    not np.isfinite(current) or score > current + 1e-9
                ):
                    orientation, orientation_key = candidate, key
    if not orientation.confident:
        notes.append(
            "Slope sign/axis evidence is weak or unavailable; inspect training_score before interpreting orientation."
        )
    p, q = orientation.apply(contrast.slope_x, contrast.slope_y)
    surface = integrate_frankot_chellappa(
        p, q, grid.pixel_size_um, valid_mask=contrast.valid_mask, boundary=boundary
    )
    features = (
        {"composition": contrast.composition_mean, "slope_x": p, "slope_y": q}
        if refinement_features
        else None
    )
    benchmarks: dict[str, HeightBenchmark] = {}
    if split is not None and primary_key is not None:
        primary = benchmark_height(
            surface.height,
            height_references[primary_key],
            split,
            reference_key=primary_key,
            calibrate=calibrate,
            extra_features=features,
            ridge_alpha=ridge_alpha,
        )
        benchmarks[primary_key] = primary
        for key, truth in height_references.items():
            if key == primary_key:
                continue
            benchmarks[key] = benchmark_height(
                surface.height,
                truth,
                split,
                reference_key=key,
                calibrate=False,
                extra_features=features,
                fitted_model=primary.model,
                fitted_reference_key=primary_key,
            )
    else:
        notes.append(
            "No usable height reference/spatial split: returning relative BSD height without validation."
        )
    if sample.name == "polymer":
        notes.append(
            "Polymer AFM/BSD correspondence uses nominal stage coordinates, not independently validated feature alignment."
        )
    return SampleReconstruction(
        sample.name,
        chosen_area,
        "ok",
        tuple(notes),
        grid,
        contrast,
        orientation,
        surface,
        benchmarks,
        compositions,
        afm_key,
        split=split,
        orientation_reference_key=orientation_key,
    )
