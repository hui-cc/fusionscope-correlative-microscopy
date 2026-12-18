"""Analytic surface recovery, leakage checks and local multimodal benchmarks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from corr_microscopy.io import Channel, Geometry, Sample, load_sample
from corr_microscopy.reconstruction import (
    SpatialSplit,
    benchmark_height,
    fit_height_model,
    height_metrics,
    integrate_frankot_chellappa,
    orient_slopes,
    reconstruct_sample,
    separate_bsd_contrast,
    spatial_train_test_split,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def periodic_surface(shape=(64, 96), spacing=(0.2, 0.3)):
    rows, cols = shape
    y, x = np.indices(shape)
    kx, ky = 2 * np.pi / (cols * spacing[0]), 2 * np.pi / (rows * spacing[1])
    x, y = x * spacing[0], y * spacing[1]
    height = (
        0.2 * np.sin(kx * x) + 0.1 * np.cos(2 * ky * y) + 0.15 * np.sin(kx * x + ky * y)
    )
    p = 0.2 * kx * np.cos(kx * x) + 0.15 * kx * np.cos(kx * x + ky * y)
    q = -0.2 * ky * np.sin(2 * ky * y) + 0.15 * ky * np.cos(kx * x + ky * y)
    return height, p, q


def quadrants(p, q, composition=1.0):
    return {
        "NE": composition * (1 + p - q),
        "NW": composition * (1 - p - q),
        "SE": composition * (1 + p + q),
        "SW": composition * (1 - p + q),
    }


def test_composition_and_directional_slopes_are_separated():
    height, p, q = periodic_surface()
    composition = 2 + height
    result = separate_bsd_contrast(quadrants(p, q, composition))
    np.testing.assert_allclose(result.composition_mean, composition)
    np.testing.assert_allclose(result.composition_sum, 4 * composition)
    np.testing.assert_allclose(result.slope_x, p, atol=1e-15)
    np.testing.assert_allclose(result.slope_y, q, atol=1e-15)
    assert result.valid_mask.all()


def test_zero_sum_nan_mask_and_unnormalized_differences():
    images = {key: np.ones((8, 8)) for key in ("NE", "NW", "SE", "SW")}
    for array in images.values():
        array[0, 0] = 0
    images["NE"][1, 1] = np.nan
    mask = np.ones((8, 8), dtype=bool)
    mask[2, 2] = False
    result = separate_bsd_contrast(images, valid_mask=mask)
    assert (
        not result.valid_mask[0, 0]
        and not result.valid_mask[1, 1]
        and not result.valid_mask[2, 2]
    )
    assert np.isnan(result.slope_x[~result.valid_mask]).all()
    p, q = np.full((8, 8), 0.1), np.full((8, 8), 0.2)
    unnormalized = separate_bsd_contrast(quadrants(p, q), normalize=False)
    np.testing.assert_allclose(unnormalized.slope_x, 4 * p)


def test_periodic_fourier_recovery_with_anisotropic_spacing():
    height, p, q = periodic_surface()
    recovered = integrate_frankot_chellappa(p, q, (0.2, 0.3), boundary="periodic")
    np.testing.assert_allclose(recovered.height, height - height.mean(), atol=1e-14)
    assert recovered.filled_fraction == 0
    assert not recovered.height.flags.writeable


def test_mean_slope_plane_and_reflection_boundary():
    y, x = np.indices((32, 48))
    expected = 0.2 * x * 0.4 - 0.3 * y * 0.6
    result = integrate_frankot_chellappa(
        np.full(x.shape, 0.2), np.full(x.shape, -0.3), (0.4, 0.6)
    )
    np.testing.assert_allclose(result.height, expected - expected.mean(), atol=1e-14)
    y, x = np.indices((80, 80))
    mound = np.exp(-((x - 40) ** 2 + (y - 40) ** 2) / 200)
    q, p = np.gradient(mound)
    reflected = integrate_frankot_chellappa(p, q)
    assert height_metrics(reflected.height, mound - mound.mean()).rmse < 0.003


def test_holes_filled_only_internally_and_regularization():
    height, p, q = periodic_surface()
    p[10:20, 20:25] = np.nan
    result = integrate_frankot_chellappa(p, q, (0.2, 0.3), boundary="periodic")
    assert np.isnan(result.height[10:20, 20:25]).all()
    assert np.isfinite(result.height[result.valid_mask]).all()
    assert result.filled_fraction == pytest.approx(50 / p.size)
    _, p, q = periodic_surface()
    smoothed = integrate_frankot_chellappa(
        p, q, (0.2, 0.3), boundary="periodic", regularization=5
    )
    assert np.std(smoothed.height) < np.std(height)


def test_auto_orientation_uses_training_only_and_handles_swapped_axes():
    height, p, q = periodic_surface()
    split = spatial_train_test_split(np.ones(height.shape, dtype=bool), gap_pixels=6)
    orientation = orient_slopes(-q, p, height, (0.2, 0.3), split.train_mask)
    assert (
        orientation.swap_axes and orientation.sign_x == 1 and orientation.sign_y == -1
    )
    assert orientation.confident and orientation.training_score > 0.99
    x, y = orientation.apply(-q, p)
    np.testing.assert_array_equal(x, p)
    np.testing.assert_array_equal(y, q)
    modified = height.copy()
    modified[~split.train_mask] = np.random.default_rng(42).normal(
        scale=1e6, size=(~split.train_mask).sum()
    )
    assert orient_slopes(-q, p, modified, (0.2, 0.3), split.train_mask) == orientation
    assert not orient_slopes(
        p * 0, q * 0, height * 0, (0.2, 0.3), split.train_mask
    ).confident


@pytest.mark.parametrize("axis", ["x", "y"])
def test_spatial_split_is_disjoint_and_has_buffer(axis):
    mask = np.ones((60, 80), dtype=bool)
    split = spatial_train_test_split(mask, axis=axis, gap_pixels=8)
    assert not (split.train_mask & split.test_mask).any()
    dimension = 1 if axis == "x" else 0
    train_end = np.nonzero(split.train_mask)[dimension].max()
    test_start = np.nonzero(split.test_mask)[dimension].min()
    assert test_start - train_end == 9


def test_linear_ridge_refinement_and_metrics_are_held_out():
    height, p, _ = periodic_surface()
    split = spatial_train_test_split(np.ones(height.shape, dtype=bool), gap_pixels=6)
    reference = 2 * height + 0.5 * p + 3
    result = benchmark_height(
        height, reference, split, extra_features={"slope": p}, ridge_alpha=0
    )
    assert result.test_metrics.rmse < 1e-12
    assert result.test_metrics.mae < 1e-12 and result.test_metrics.pearson > 0.99999
    np.testing.assert_allclose(result.model.coefficients, (2, 0.5), atol=1e-12)
    assert np.isnan(result.residual_map[~split.test_mask]).all()
    changed = reference.copy()
    changed[split.test_mask] += 10
    changed_result = benchmark_height(
        height, changed, split, extra_features={"slope": p}, ridge_alpha=0
    )
    np.testing.assert_array_equal(
        result.model.coefficients, changed_result.model.coefficients
    )
    np.testing.assert_array_equal(result.prediction, changed_result.prediction)
    assert changed_result.test_metrics.rmse == pytest.approx(10)


def test_saved_benchmarks_reuse_afm_model_scale():
    height, _, _ = periodic_surface()
    split = spatial_train_test_split(np.ones(height.shape, dtype=bool))
    primary = benchmark_height(
        height, 2 * height + 3, split, reference_key="AFM", ridge_alpha=0
    )
    saved = benchmark_height(
        height,
        9 * height + 5,
        split,
        calibrate=False,
        fitted_model=primary.model,
        fitted_reference_key="AFM",
    )
    assert saved.model is primary.model
    assert saved.calibration_reference_key == "AFM"
    assert saved.model.coefficients[0] == pytest.approx(2)
    assert (
        saved.test_metrics.rmse > 0.1
    )  # No target-specific scale fit to hide disagreement.


def test_ridge_training_cap_and_baseline_without_calibration():
    height, _, _ = periodic_surface()
    split = spatial_train_test_split(np.ones(height.shape, dtype=bool))
    model = fit_height_model(
        {"height": height},
        2 * height + 1,
        split.train_mask,
        ridge_alpha=1,
        max_fit_pixels=100,
    )
    assert model.fit_pixels == 100
    baseline = benchmark_height(height, height + 5, split, calibrate=False)
    assert baseline.model is None and baseline.gauge_offset == pytest.approx(5)
    assert baseline.test_metrics.rmse < 1e-12


def test_empty_targets_and_undefined_pearson_are_structured():
    height, _, _ = periodic_surface()
    split = spatial_train_test_split(np.ones(height.shape, dtype=bool))
    empty = benchmark_height(height, np.full(height.shape, np.nan), split)
    assert empty.status == "insufficient_support" and empty.test_metrics.pixels == 0
    assert np.isnan(empty.residual_map).all()
    assert np.isnan(height_metrics(height * 0, height * 0).pearson)


@pytest.mark.parametrize(
    "case",
    ["quadrants", "shape", "spacing", "boundary", "empty", "split", "overlap", "ridge"],
)
def test_invalid_inputs(case):
    a = np.ones((10, 10))
    with pytest.raises(ValueError):
        if case == "quadrants":
            separate_bsd_contrast({"NE": a})
        elif case == "shape":
            integrate_frankot_chellappa(a, a[:5])
        elif case == "spacing":
            integrate_frankot_chellappa(a, a, (0, 1))
        elif case == "boundary":
            integrate_frankot_chellappa(a, a, boundary="unknown")
        elif case == "empty":
            integrate_frankot_chellappa(a * np.nan, a)
        elif case == "split":
            spatial_train_test_split(a.astype(bool), gap_pixels=100)
        elif case == "overlap":
            benchmark_height(
                a, a, SpatialSplit(a.astype(bool), a.astype(bool), "x", 5, 0)
            )
        elif case == "ridge":
            fit_height_model({"height": a}, a, a.astype(bool), ridge_alpha=-1)


def make_channel(tmp_path, key, data, kind, quadrant=None, name=None):
    path = tmp_path / f"{name or key}.npy"
    np.save(path, data)
    rows, cols = data.shape
    extent = (0, (cols - 1) * 0.2, 0, (rows - 1) * 0.3)
    geometry = Geometry((extent[1], extent[3]), (0, 0), (0.2, 0.3), extent)
    return Channel(
        key,
        (path,),
        path.with_suffix(".json"),
        {},
        "direct",
        kind,
        data.shape,
        data.dtype,
        "um" if kind != "bsd_quadrant" else "a.u.",
        geometry,
        "main",
        quadrant=quadrant,
    )


def synthetic_sample(tmp_path):
    height, p, q = periodic_surface()
    channels = {
        key: make_channel(tmp_path, key, data, "bsd_quadrant", quadrant=key)
        for key, data in quadrants(p / 2, q / 2).items()
    }
    channels["afm"] = make_channel(
        tmp_path, "afm", height + 2, "afm_topography", name="afm_height_trace_processed"
    )
    channels["saved_height"] = make_channel(
        tmp_path, "saved_height", height + 5, "bsd_reconstruction"
    )
    return Sample("brass", tmp_path, channels, {})


def test_end_to_end_known_surface_and_pipeline_leakage(tmp_path):
    sample = synthetic_sample(tmp_path)
    result = reconstruct_sample(
        sample, boundary="periodic", ridge_alpha=0, gap_pixels=6
    )
    assert result.status == "ok" and result.orientation.confident
    assert result.benchmarks["afm"].test_metrics.rmse < 1e-12
    assert result.benchmarks["saved_height"].test_metrics.rmse < 1e-12
    assert result.benchmarks["afm"].model.coefficients[0] == pytest.approx(2)
    np.testing.assert_array_equal(
        result.best_available_height, result.calibrated_height_um
    )
    truth = sample.channels["afm"].data.copy()
    truth[result.split.test_mask] += 100
    modified_path = tmp_path / "modified_afm.npy"
    np.save(modified_path, truth)
    changed_channels = dict(sample.channels)
    changed_channels["afm"] = replace(sample.channels["afm"], files=(modified_path,))
    changed = reconstruct_sample(
        replace(sample, channels=changed_channels),
        boundary="periodic",
        ridge_alpha=0,
        gap_pixels=6,
    )
    assert result.orientation == changed.orientation
    np.testing.assert_array_equal(
        result.calibrated_height_um, changed.calibrated_height_um
    )
    assert changed.benchmarks["afm"].test_metrics.rmse == pytest.approx(100)


def test_missing_bsd_and_no_reference_do_not_crash(tmp_path):
    sample = synthetic_sample(tmp_path)
    fallback = reconstruct_sample(
        replace(sample, name="wire", channels={"afm": sample.channels["afm"]})
    )
    assert fallback.status == "no_bsd" and fallback.fallback_afm is not None
    assert fallback.best_available_height is not None
    no_truth = reconstruct_sample(
        replace(
            sample,
            channels={
                k: v for k, v in sample.channels.items() if v.kind == "bsd_quadrant"
            },
        )
    )
    assert no_truth.status == "ok" and not no_truth.benchmarks
    assert no_truth.calibrated_height_um is None and no_truth.surface is not None


def test_orientation_can_use_saved_bsd_when_afm_gradients_are_flat(tmp_path):
    sample = synthetic_sample(tmp_path)
    flat = np.zeros(sample.channels["afm"].shape)
    flat_path = tmp_path / "flat_afm.npy"
    np.save(flat_path, flat)
    channels = dict(sample.channels)
    channels["afm"] = replace(channels["afm"], files=(flat_path,))
    changed = replace(sample, channels=channels)
    automatic = reconstruct_sample(changed, boundary="periodic")
    afm_only = reconstruct_sample(
        changed, boundary="periodic", orientation_reference="afm"
    )
    assert automatic.orientation_reference_key == "saved_height"
    assert automatic.orientation.confident
    assert not afm_only.orientation.confident


def test_missing_or_empty_quadrants_have_structured_status(tmp_path):
    empty = reconstruct_sample(Sample("wire", tmp_path, {}, {}))
    assert empty.status == "no_bsd" and empty.best_available_height is None
    sample = synthetic_sample(tmp_path)
    channels = dict(sample.channels)
    for key in ("NE", "NW", "SE", "SW"):
        path = tmp_path / f"empty_{key}.npy"
        np.save(path, np.full(channels[key].shape, np.nan))
        channels[key] = replace(channels[key], files=(path,))
    result = reconstruct_sample(replace(sample, channels=channels))
    assert result.status == "insufficient_support" and result.surface is None


@pytest.fixture(scope="module")
def samples():
    if not all((RAW / name).is_dir() for name in ("brass", "polymer", "wire")):
        pytest.skip("Local raw datasets have not been extracted")
    return {name: load_sample(name, RAW) for name in ("brass", "polymer", "wire")}


@pytest.mark.parametrize(
    "name,area",
    [("brass", "main"), ("polymer", "fine_area"), ("polymer", "broad_area")],
)
def test_real_datasets_have_honest_metrics_and_residual_maps(
    samples, name, area, capsys
):
    sample = samples[name]
    before = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sample.root.rglob("*")
        if p.is_file()
    }
    result = reconstruct_sample(
        sample, area=area, shape_yx=(128, 128), gap_pixels=4, refinement_features=True
    )
    assert result.status == "ok" and result.grid.shape == (128, 128)
    assert (
        result.afm_reference_key is not None and result.calibrated_height_um is not None
    )
    afm = result.benchmarks[result.afm_reference_key]
    assert afm.status == "ok" and afm.test_metrics.pixels > 100
    assert np.isfinite(
        [afm.test_metrics.rmse, afm.test_metrics.mae, afm.test_metrics.pearson]
    ).all()
    assert not (result.split.train_mask & afm.test_mask).any()
    for benchmark in result.benchmarks.values():
        assert np.isnan(benchmark.residual_map[~benchmark.test_mask]).all()
        if benchmark.status == "ok":
            assert benchmark.calibration_reference_key == result.afm_reference_key
            assert benchmark.model is afm.model
    after = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sample.root.rglob("*")
        if p.is_file()
    }
    assert before == after
    with capsys.disabled():
        print(
            f"{name}/{area}: held-out AFM RMSE={afm.test_metrics.rmse:.4f} um, "
            f"MAE={afm.test_metrics.mae:.4f} um, r={afm.test_metrics.pearson:.3f}"
        )
    if name == "brass":
        assert (
            result.benchmarks["SEM_BSD_AFM/height_shape_from_shading_raw"].status
            == "insufficient_support"
        )


def test_wire_is_an_explicit_afm_fallback(samples):
    result = reconstruct_sample(samples["wire"])
    assert result.status == "no_bsd" and not result.benchmarks
    assert result.fallback_afm.area == "60um"
    np.testing.assert_array_equal(
        result.best_available_height, result.fallback_afm.data
    )
