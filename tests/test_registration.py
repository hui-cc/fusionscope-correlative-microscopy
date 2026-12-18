"""Known-transform unit tests and comparisons with the authors' saved exports."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from corr_microscopy.io import Channel, Geometry, load_sample
from corr_microscopy.registration import (
    ReferenceGrid,
    alignment_metrics,
    apply_overlap_mask,
    build_reference_grid,
    compare_overlap_mask,
    compare_saved,
    fit_landmark_affine,
    grid_from_geometry,
    locate_in_overview,
    refine_alignment,
    register_wire,
    resample_array,
    resample_channel,
    saved_alignment,
    transform_points,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def grid(shape=(64, 64), origin=(0, 0), pitch=(1, 1)):
    matrix = np.diag((*pitch, 1.0))
    matrix[:2, 2] = origin
    return ReferenceGrid(shape, matrix)


def channel(tmp_path, name, data, *, origin=(0, 0), size=None):
    path = tmp_path / f"{name}.npy"
    np.save(path, data)
    rows, cols = data.shape
    size = size or (cols, rows)
    geometry = Geometry(size, origin, (size[0] / cols, size[1] / rows))
    return Channel(
        name,
        (path,),
        path.with_suffix(".json"),
        {},
        "direct",
        "se",
        data.shape,
        data.dtype,
        "a.u.",
        geometry,
        "main",
    )


def texture(shape=(64, 64)):
    return ndimage.gaussian_filter(np.random.default_rng(42).normal(size=shape), 1.2)


def test_frame_endpoints_signed_axes_and_rotation():
    geometry = Geometry((6, 4), (10, 20), (2, 2), (10, 4, 20, 24), rotation_deg=90)
    reference = grid_from_geometry(geometry, (3, 4))
    assert reference.pixel_size_um == pytest.approx((2, 2))
    np.testing.assert_allclose(
        reference.to_stage([[0, 0], [3, 2]]), [[10, 20], [6, 14]]
    )
    np.testing.assert_allclose(
        reference.to_pixel([[10, 20], [6, 14]]), [[0, 0], [3, 2]], atol=1e-12
    )
    assert reference.convention == "frame_endpoints"


def test_region_convention_and_custom_shape():
    geometry = Geometry((60, 30), (100, 200), (0.12, 0.06))
    centres = grid_from_geometry(geometry, (100, 200))
    endpoints = grid_from_geometry(geometry, (100, 200), region_convention="endpoints")
    assert centres.pixel_size_um == pytest.approx((0.3, 0.3))
    np.testing.assert_allclose(centres.to_stage([0, 0]), (100.15, 200.15))
    np.testing.assert_allclose(
        endpoints.to_stage([[0, 0], [199, 99]]), [[100, 200], [160, 230]]
    )
    assert centres.convention == "region_centres"


def test_identity_preserves_nan_signal_and_inputs():
    data = texture()
    data[8:12, 20:25] = np.nan
    before = data.copy()
    result = resample_array(data, grid(), grid())
    np.testing.assert_array_equal(result.data, data)
    np.testing.assert_array_equal(result.valid_mask, np.isfinite(data))
    np.testing.assert_array_equal(data, before)
    assert not result.data.flags.writeable
    assert not result.valid_mask.flags.writeable


def test_linear_physical_interpolation_and_exact_overlap():
    source = grid((3, 3), origin=(1, 1))
    target = grid((9, 9), pitch=(0.5, 0.5))
    y, x = np.indices(source.shape)
    data = 2 * (x + 1) + 3 * (y + 1)
    result = resample_array(data, source, target)
    yy, xx = np.indices(target.shape)
    expected_mask = (xx >= 2) & (xx <= 6) & (yy >= 2) & (yy <= 6)
    np.testing.assert_array_equal(result.valid_mask, expected_mask)
    np.testing.assert_allclose(
        result.data[expected_mask], (xx + 1.5 * yy)[expected_mask]
    )
    assert np.isnan(result.data[~expected_mask]).all()


def test_nan_neighbours_and_explicit_masks_do_not_bridge_gaps():
    data = np.ones((3, 3))
    data[1, 1] = np.nan
    source_mask = np.ones_like(data, dtype=bool)
    source_mask[0, 0] = False
    reference_mask = np.ones((5, 5), dtype=bool)
    reference_mask[:, -1] = False
    result = resample_array(
        data,
        grid((3, 3)),
        grid((5, 5), pitch=(0.5, 0.5)),
        source_mask=source_mask,
        reference_mask=reference_mask,
    )
    assert not result.valid_mask[1:4, 1:4].any()
    assert not result.valid_mask[:, -1].any()
    assert not result.valid_mask[0, 0]
    assert np.isnan(result.data[~result.valid_mask]).all()


def test_mask_resampling_uses_nearest_neighbour():
    data = np.array([[0, 1], [1, 0]])
    result = resample_array(data, grid((2, 2)), grid((3, 3), pitch=(0.5, 0.5)), order=0)
    assert set(np.unique(result.data)) == {0, 1}
    assert result.valid_mask.all()  # Zero is a valid mask value, not missing data.


def test_stage_affine_and_landmark_affine():
    source = np.array([[0, 0], [2, 0], [0, 3], [4, 5]], dtype=float)
    truth = np.array([[1.1, 0.2, 3], [-0.1, 0.8, 2], [0, 0, 1]])
    target = transform_points(truth, source)
    estimated = fit_landmark_affine(source, target)
    np.testing.assert_allclose(estimated, truth, atol=1e-12)
    data = np.arange(25).reshape(5, 5)
    translation = np.eye(3)
    translation[:2, 2] = (2, 1)
    result = resample_array(
        data, grid((5, 5)), grid((8, 8)), stage_transform_um=translation
    )
    np.testing.assert_array_equal(result.data[1:6, 2:7], data)
    assert result.valid_mask.sum() == 25


def test_affine_resampling_applies_rotation_without_wraparound():
    data = np.arange(12, dtype=float).reshape(3, 4)
    rotation = np.array([[0, -1, 2], [1, 0, 0], [0, 0, 1]], dtype=float)
    result = resample_array(
        data, grid(data.shape), grid((4, 3)), pixel_transform_xy=rotation
    )
    np.testing.assert_array_equal(result.data, np.rot90(data, -1))
    assert result.valid_mask.all()


def test_subpixel_refinement_sign_and_physical_units():
    reference = texture((96, 96))
    shifted = np.fft.ifftn(
        ndimage.fourier_shift(np.fft.fftn(reference), (2.4, -3.2))
    ).real
    raster = grid(reference.shape, pitch=(0.2, 0.3))
    initial = resample_array(shifted, raster, raster)
    refined = refine_alignment(reference, initial, max_shift_pixels=10)
    assert refined.refinement.accepted
    assert refined.refinement.shift_yx_pixels == pytest.approx((-2.4, 3.2), abs=0.1)
    assert refined.refinement.shift_xy_um == pytest.approx((0.64, -0.72), abs=0.03)
    assert refined.refinement.correlation_after > 0.99
    assert refined.refinement.correlation_after > refined.refinement.correlation_before
    assert not refined.valid_mask[0, 0]  # No periodic wraparound during application.


def test_masked_refinement():
    reference = texture((96, 96))
    shifted = ndimage.shift(reference, (4, -7), order=1, mode="constant", cval=np.nan)
    raster = grid(reference.shape)
    initial = resample_array(shifted, raster, raster)
    refined = refine_alignment(reference, initial, max_shift_pixels=15)
    assert refined.refinement.accepted
    assert refined.refinement.shift_yx_pixels == pytest.approx((-4, 7), abs=0.1)
    assert refined.refinement.correlation_after > 0.999
    assert "integer-pixel" in refined.refinement.reason


def test_gradient_refinement_handles_reversed_modality_contrast():
    reference = texture((96, 96))
    moving = -np.roll(reference, (3, -4), axis=(0, 1))
    raster = grid(reference.shape)
    result = refine_alignment(
        reference,
        resample_array(moving, raster, raster),
        feature_mode="gradient",
        max_shift_pixels=10,
    )
    assert result.refinement.accepted
    assert result.refinement.shift_yx_pixels == pytest.approx((-3, 4), abs=0.2)


def test_overlap_mask_comparison_is_explicit_and_does_not_mutate():
    data = np.ones((8, 8))
    raster = grid(data.shape)
    valid = np.zeros(data.shape, dtype=bool)
    valid[1:3, 2:6] = True
    result = resample_array(data, raster, raster, source_mask=valid)
    saved = valid[::-1].copy()
    comparison = compare_overlap_mask(result, saved)
    assert comparison.orientation == "flipped_y" and comparison.accepted
    assert comparison.flipped_y_iou == 1 and comparison.direct_iou == 0
    np.testing.assert_array_equal(saved, valid[::-1])
    np.testing.assert_array_equal(
        apply_overlap_mask(result, comparison.aligned_mask).valid_mask, valid
    )
    unmatched = np.zeros(data.shape, dtype=bool)
    assert not compare_overlap_mask(result, unmatched).accepted


def test_refinement_rejects_flat_large_shift_and_unrelated_images():
    raster = grid()
    flat = resample_array(np.ones(raster.shape), raster, raster)
    assert not refine_alignment(np.ones(raster.shape), flat).refinement.accepted
    data = texture()
    shifted = np.roll(data, 10, axis=0)
    result = resample_array(shifted, raster, raster)
    rejected = refine_alignment(data, result, max_shift_pixels=2)
    assert not rejected.refinement.accepted
    assert "bound" in rejected.refinement.reason
    np.testing.assert_array_equal(rejected.data, result.data)
    other = np.random.default_rng(3).normal(size=raster.shape)
    assert not refine_alignment(other, result, min_correlation=0.9).refinement.accepted
    empty = resample_array(data, raster, grid(origin=(1000, 1000)))
    assert not refine_alignment(data, empty).refinement.accepted


def test_overview_location_with_independent_origins_and_unique_match(tmp_path):
    field_data = texture((32, 32))
    overview_data = np.random.default_rng(7).normal(scale=0.1, size=(128, 128))
    overview_data[47:79, 23:55] = field_data
    fine = channel(tmp_path, "fine", field_data, origin=(1000, -500))
    overview = channel(tmp_path, "overview", overview_data)
    location = locate_in_overview(fine, overview)
    assert location.accepted
    assert location.origin_xy_pixels == pytest.approx((23, 47))
    assert location.correlation > 0.999
    assert not resample_channel(fine, overview).valid_mask.any()
    matched = resample_channel(
        fine, overview, stage_transform_um=location.stage_transform_um
    )
    np.testing.assert_allclose(matched.data[47:79, 23:55], field_data, atol=1e-12)


def test_overview_search_honours_physical_scale_and_antialiasing(tmp_path):
    data = texture((128, 128))
    # Physical pitch ratio is 1:4; this is the expected anti-aliased template.
    reduced = ndimage.gaussian_filter(data.astype(np.float32), sigma=1.5)[::4, ::4]
    overview_data = np.random.default_rng(7).normal(scale=0.1, size=(128, 128))
    overview_data[60:92, 40:72] = reduced
    fine = channel(tmp_path, "fine", data, size=(32, 32))
    overview = channel(tmp_path, "overview", overview_data)
    location = locate_in_overview(fine, overview)
    assert location.accepted
    assert location.origin_xy_pixels == pytest.approx((40, 60))
    assert location.source_to_overview_xy[0, 0] == pytest.approx(0.25)


def test_overview_rejects_ambiguous_repeated_match(tmp_path):
    data = texture((24, 24))
    overview_data = np.random.default_rng(7).normal(scale=0.1, size=(100, 100))
    overview_data[10:34, 10:34] = data
    overview_data[60:84, 60:84] = data
    location = locate_in_overview(
        channel(tmp_path, "fine", data), channel(tmp_path, "overview", overview_data)
    )
    assert not location.accepted
    assert location.correlation == pytest.approx(location.second_correlation, abs=1e-6)


def test_metrics_empty_constant_and_mismatched_images():
    metrics = alignment_metrics(np.ones((4, 4)), np.ones((4, 4)))
    assert np.isnan(metrics.correlation)
    assert metrics.rmse == 0 and metrics.mask_iou == 1
    empty = alignment_metrics(np.ones((4, 4)), np.full((4, 4), np.nan))
    assert empty.valid_pixels == 0 and np.isnan(empty.rmse)
    with pytest.raises(ValueError, match="matching 2D"):
        alignment_metrics(np.ones((4, 4)), np.ones((3, 3)))


@pytest.mark.parametrize(
    "matrix", [np.zeros((3, 3)), np.eye(2), np.full((3, 3), np.nan)]
)
def test_invalid_affines(matrix):
    with pytest.raises(ValueError, match="affine"):
        ReferenceGrid((4, 4), matrix)


def test_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        grid_from_geometry(Geometry((1, 1), (0, 0), (1, 1)), (1, 2))
    with pytest.raises(ValueError, match="Stage origin"):
        grid_from_geometry(Geometry((1, 1), None, (1, 1)), (2, 2))
    with pytest.raises(ValueError, match="noncollinear"):
        fit_landmark_affine(
            np.array([[0, 0], [1, 1], [2, 2]]), np.array([[0, 0], [1, 1], [2, 2]])
        )
    with pytest.raises(ValueError, match="Mask shape"):
        resample_array(
            np.ones((4, 4)), grid((4, 4)), grid((4, 4)), source_mask=np.ones((3, 3))
        )
    with pytest.raises(ValueError, match="either"):
        resample_array(
            np.ones((4, 4)),
            grid((4, 4)),
            grid((4, 4)),
            stage_transform_um=np.eye(3),
            pixel_transform_xy=np.eye(3),
        )
    with pytest.raises(ValueError, match="order"):
        resample_array(np.ones((4, 4)), grid((4, 4)), grid((4, 4)), order=3)
    flat = channel(tmp_path, "flat", np.ones((8, 8)))
    with pytest.raises(ValueError, match="geometry"):
        build_reference_grid(replace(flat, geometry=None))
    with pytest.raises(ValueError, match="Flat"):
        locate_in_overview(flat, channel(tmp_path, "overview", np.ones((32, 32))))


@pytest.fixture(scope="module")
def samples():
    if not all((RAW / sample).is_dir() for sample in ("brass", "polymer", "wire")):
        pytest.skip("Local raw datasets have not been extracted")
    return {name: load_sample(name, RAW) for name in ("brass", "polymer", "wire")}


@pytest.mark.parametrize("element", ["Cu", "Zn"])
def test_brass_metadata_matches_saved_eds(samples, element):
    sample = samples["brass"]
    result = resample_channel(
        sample[f"eds_{element}_element_map"], sample["sem_secondary_electron"]
    )
    metrics = compare_saved(result, sample[f"eds_{element}_map_on_sem_grid"])
    assert metrics.valid_pixels == 1_000_000
    assert metrics.rmse < 1e-9
    assert metrics.correlation > 0.99999
    assert metrics.mask_iou == 1


@pytest.mark.parametrize(
    "direction,state",
    [
        ("trace", "processed"),
        ("trace", "acquired"),
        ("retrace", "processed"),
        ("retrace", "acquired"),
    ],
)
def test_brass_saved_feature_affine_vs_metadata(samples, direction, state):
    sample = samples["brass"]
    source = sample[f"afm_height_{direction}_{state}"]
    reference = sample["sem_secondary_electron"]
    saved = sample[f"afm_height_{direction}_{state}_feature_aligned_to_sem"]
    nominal = resample_channel(source, reference)
    reproduced = saved_alignment(source, reference, saved)
    metrics = compare_saved(reproduced, saved)
    assert metrics.rmse < 1e-6
    assert metrics.correlation > 0.99999 and metrics.mask_iou > 0.9999
    assert compare_saved(nominal, saved).rmse > metrics.rmse + 0.001
    # Fine registration against a known export, without using it to fit metadata.
    shifted = np.eye(3)
    shifted[:2, 2] = (3, -2)
    perturbed = resample_channel(
        source,
        reference,
        pixel_transform_xy=shifted @ reproduced.source_to_reference_xy,
    )
    refined = refine_alignment(
        saved.data,
        perturbed,
        reference_mask=saved.valid_mask,
        max_shift_pixels=10,
        min_correlation=0.95,
        min_improvement=1e-6,
    )
    assert refined.refinement.accepted
    assert refined.refinement.shift_yx_pixels == pytest.approx((2, -3), abs=0.2)


def test_brass_saved_coordinate_overlap(samples):
    sample = samples["brass"]
    afm = sample["afm_height_trace_processed"]
    result = resample_channel(sample["height_shape_from_shading_processed"], afm)
    expected = sample["afm_coordinate_overlap_mask"].data.astype(bool)
    np.testing.assert_array_equal(result.valid_mask, expected)
    metrics = compare_saved(result, sample["bsd_height_on_afm_coordinate_grid"])
    assert metrics.rmse < 1e-6 and metrics.mask_iou == 1


@pytest.mark.parametrize(
    "area,reference", [("fine_area", "sem_se_7p5kV"), ("broad_area", "sem_se_broad")]
)
def test_polymer_physical_grid_and_nominal_mask(samples, area, reference):
    sample = samples["polymer"]
    prefix = f"{area}/SEM_BSD_AFM/"
    ref = sample[prefix + reference]
    afm = sample[prefix + "afm_topography_retrace"]
    mask_name = (
        "afm_nominal_overlap_mask"
        if area == "fine_area"
        else "broad_area_afm_nominal_overlap_mask"
    )
    nominal_mask = sample[prefix + mask_name].data.astype(bool)
    result = resample_channel(afm, ref)
    assert result.grid.shape == (1000, 1000)
    assert 0.29 < result.overlap_fraction < 0.43
    # Saved nominal masks reverse y relative to the documented frame endpoints.
    comparison = compare_overlap_mask(result, nominal_mask)
    assert comparison.accepted and comparison.orientation == "flipped_y"
    assert comparison.flipped_y_iou > 0.99
    assert comparison.flipped_y_iou > comparison.direct_iou
    constrained = apply_overlap_mask(result, comparison.aligned_mask)
    assert not constrained.valid_mask[~comparison.aligned_mask].any()
    quadrant = sample.select("bsd_quadrant", area=area)[0]
    same_grid = resample_channel(quadrant, ref)
    np.testing.assert_allclose(same_grid.data, quadrant.data, equal_nan=True)


def test_polymer_coarse_eds_to_se(samples):
    sample = samples["polymer"]
    ref = sample["fine_area/SEM_BSD_AFM/sem_se_15kV"]
    source = sample.eds_maps["Si"][0]
    result = resample_channel(source, ref)
    assert result.data.shape == ref.shape == (1000, 1000)
    assert result.overlap_fraction > 0.99
    assert np.nanmin(result.data) >= np.nanmin(source.data) - 1e-12
    assert np.nanmax(result.data) <= np.nanmax(source.data) + 1e-12


def test_wire_nested_multiscale_and_overview_is_unconfirmed(samples, capsys):
    wire = samples["wire"]
    before = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in wire.root.rglob("*")
        if p.is_file()
    }
    result = register_wire(wire)
    assert result.reference60.shape == (1000, 1000)
    assert len(result.nested20_on60) == 2
    for nested in result.nested20_on60.values():
        assert 0.109 < nested.overlap_fraction < 0.113
        assert np.isfinite(nested.data[nested.valid_mask]).all()
    assert not result.field60_on_overview.valid_mask.any()
    assert not result.overview_location.accepted
    assert result.overview_location.correlation < 0.2
    assert "separate experiments" in result.overview_location.reason
    with capsys.disabled():
        print(
            f"wire 60 to 700 um: unconfirmed, template NCC={result.overview_location.correlation:.3f}"
        )
    after = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in wire.root.rglob("*")
        if p.is_file()
    }
    assert before == after


def test_wire60_eds_and_afm_share_physical_grid(samples):
    wire = samples["wire"]
    grid60 = build_reference_grid(wire["se_60um_4000px"], (1000, 1000))
    for stem in ("eds_Cu_60um_1000px", "afm_topography_retrace_60um_500px"):
        result = resample_channel(wire[stem], grid60)
        assert result.overlap_fraction > 0.99
        assert result.data.shape == (1000, 1000)
    nominal = register_wire(wire, locate_overview=False, reference_shape=(200, 200))
    assert nominal.overview_location is None
    assert not nominal.field60_on_overview.valid_mask.any()


def test_wire_explicit_landmark_stage_transform_is_applied(samples):
    wire = samples["wire"]
    source = build_reference_grid(wire["se_60um_4000px"])
    target = build_reference_grid(wire["se_700um_1000px"])
    # A hypothetical caller-provided landmark placement tests the API only;
    # this is deliberately not asserted to be the real dataset location.
    transform = np.eye(3)
    transform[:2, 2] = target.to_stage([200, 300]) - source.to_stage([0, 0])
    result = register_wire(
        wire,
        locate_overview=False,
        reference_shape=(128, 128),
        overview_stage_transform_um=transform,
    )
    assert result.overview_location is None
    assert result.field60_on_overview.method == "stage_affine"
    assert 0.006 < result.field60_on_overview.overlap_fraction < 0.009
