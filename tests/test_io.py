"""Synthetic unit tests plus integration checks on the ignored local datasets."""

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from corr_microscopy.io import load_sample

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="module")
def samples():
    if not all((RAW / name).is_dir() for name in ("brass", "polymer", "wire")):
        pytest.skip(
            "Extract the three local datasets under data/raw to run integration checks"
        )
    return {name: load_sample(name, RAW) for name in ("brass", "polymer", "wire")}


def raw_snapshot():
    return {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in RAW.rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize(
    "name,channels,files", [("brass", 30, 38), ("polymer", 57, 60), ("wire", 17, 17)]
)
def test_dataset_inventory_and_all_arrays(samples, capsys, name, channels, files):
    before = raw_snapshot()
    sample = samples[name]
    with capsys.disabled():
        print(sample.inventory_summary())
    assert len(sample.channels) == channels
    assert sum(len(c.files) for c in sample.channels.values()) == files
    discovered = {
        p
        for p in sample.root.rglob("*")
        if p.suffix.lower() in {".tif", ".tiff", ".npy"}
    }
    assert {p for c in sample.channels.values() for p in c.files} == discovered
    for channel in sample.channels.values():
        assert channel.metadata_path.is_file()
        assert channel.metadata
        assert channel.data.shape == channel.shape
        assert channel.data.dtype == channel.dtype
        assert not channel.data.flags.writeable
        assert channel.kind != "other"
        if len(channel.shape) >= 2:
            assert channel.geometry is not None, channel.key
            assert all(p > 0 for p in channel.geometry.pixel_size_um)
    assert raw_snapshot() == before


def test_quadrants_and_reconstruction_accessors(samples):
    for name, per_quadrant in (("brass", 1), ("polymer", 2)):
        sample = samples[name]
        assert set(sample.bsd_quadrants) == {"NE", "NW", "SE", "SW"}
        assert all(
            len(group) == per_quadrant for group in sample.bsd_quadrants.values()
        )
        assert sample.bsd_reconstructions
        assert sample.se and sample.afm_topography and sample.eds_maps
    assert not samples["wire"].bsd_quadrants
    assert not samples["wire"].bsd_reconstructions
    assert len(samples["wire"].afm_phase) == 1
    assert samples["wire"].afm_phase[0].units == "rad"


def test_brass_coordinates_and_aligned_grid(samples):
    brass = samples["brass"]
    se = brass["sem_secondary_electron"]
    afm = brass["afm_height_trace_processed"]
    aligned = brass["afm_height_trace_processed_feature_aligned_to_sem"]
    assert se.geometry.scan_size_um == pytest.approx((27.86882781982422,) * 2)
    assert se.geometry.pixel_size_um == pytest.approx((0.02786882781982422,) * 2)
    assert afm.geometry.scan_size_um == pytest.approx(
        (24.012828826904297, 24.080795288085938)
    )
    assert aligned.geometry.frame_extent_um == se.geometry.frame_extent_um
    assert aligned.geometry.pixel_size_um == se.geometry.pixel_size_um
    assert aligned.units == afm.units == "um"
    assert aligned.aligned_to == "SEM"
    assert aligned.metadata["registration_transform"]["rotation_degrees"] == 0
    x, y = se.geometry.frame_axes_um(se.shape)
    frame = se.metadata["frame_info"]
    assert (x[0], x[-1], y[0], y[-1]) == pytest.approx(
        (frame["xStart"], frame["xEnd"], frame["yStart"], frame["yEnd"])
    )
    assert x[1] - x[0] == pytest.approx(se.geometry.scan_size_um[0] / 999)
    assert (
        brass["eds_Cu_map_on_sem_grid"].geometry.frame_extent_um
        == se.geometry.frame_extent_um
    )


def test_nan_and_explicit_overlap_masks(samples):
    brass = samples["brass"]
    aligned = brass["afm_height_trace_processed_feature_aligned_to_sem"]
    assert aligned.nan_mask.any()
    np.testing.assert_array_equal(aligned.valid_mask, np.isfinite(aligned.data))
    # Nominal coordinate masks must not constrain feature-aligned exports.
    assert aligned.overlap_mask is None
    resampled = brass["bsd_height_on_afm_coordinate_grid"]
    expected = brass["afm_coordinate_overlap_mask"].data.astype(bool)
    np.testing.assert_array_equal(resampled.overlap_mask, expected)
    np.testing.assert_array_equal(
        resampled.valid_mask, np.isfinite(resampled.data) & expected
    )
    assert expected.sum() == 95634
    assert len(brass.overlap_masks) == 2
    assert len(samples["polymer"].overlap_masks) == 3


def test_polymer_area_selection_and_ambiguous_stems(samples):
    polymer = samples["polymer"]
    with pytest.raises(KeyError, match="found 2"):
        polymer["afm_topography_retrace"]
    fine = polymer["fine_area/SEM_BSD_AFM/afm_topography_retrace"]
    broad = polymer["broad_area/SEM_BSD_AFM/afm_topography_retrace"]
    assert fine.area == "fine_area" and broad.area == "broad_area"
    assert fine.geometry.stage_origin_um != broad.geometry.stage_origin_um
    assert len(polymer.select("bsd_quadrant", area="fine_area")) == 4
    mask = polymer["fine_area/SEM_BSD_AFM/afm_nominal_overlap_mask"]
    assert np.count_nonzero(mask.data) == mask.metadata["mask_pixel_count"] == 303050
    assert fine.geometry.correlated is False


@pytest.mark.parametrize("name", ["brass", "polymer"])
def test_spectral_indexing_and_energy_axis(samples, name):
    sample = samples[name]
    cube = sample.spectral_cubes[0]
    assert cube.shape == (90, 90, 2048)
    assert cube.dtype == np.dtype("float64")
    assert cube.energy_eV.shape == (2048,)
    static = cube.metadata.get(
        "static_metadata", cube.metadata.get("acquisition_metadata")
    )
    np.testing.assert_allclose(
        cube.energy_eV, static["offset"] + np.arange(2048) * static["eVperBin"]
    )
    assert cube.data[45, 45, :].shape == cube.energy_eV.shape
    assert cube.geometry.scan_size_um == (40, 40)
    assert cube.geometry.pixel_size_um == pytest.approx((40 / 90,) * 2)
    for channel in sample.select("spectrum"):
        assert channel.energy_eV.shape == channel.shape
        assert channel.geometry is None


def test_shared_sidecar_provenance(samples):
    brass = samples["brass"]
    assert brass["eds_spectral_cube_counts"].metadata_source == "shared"
    assert (
        brass["eds_spectral_cube_counts"].metadata_path.name
        == "eds_spectral_cube_metadata.json"
    )
    assert brass["eds_point_spectrum_energy_eV"].units == "eV"
    assert brass["eds_point_spectrum_energy_eV"].metadata_source == "shared"
    assert samples["polymer"]["eds_liveTime"].metadata_source == "shared"
    assert (
        samples["polymer"]["eds_liveTime"].units is None
    )  # Do not inherit cube count units.


def test_wire_scales_nan_count_and_absent_cube(samples):
    wire = samples["wire"]
    assert not wire.spectral_cubes
    assert {c.area for c in wire.channels.values()} == {"20um", "60um", "700um"}
    se = wire["se_60um_4000px"]
    assert se.geometry.scan_size_um == (60, 60)
    assert se.geometry.pixel_size_um == (0.015, 0.015)
    wide = wire["se_700um_1000px"]
    assert wide.geometry.scan_size_um == pytest.approx((700, 674.4251708984375))
    assert wide.nan_mask.sum() == wide.metadata["nan_pixel_count"] == 70
    assert wire["afm_topography_retrace_60um_500px"].geometry.correlated is True
    assert {c.area for c in wire.eds_maps["Cu"]} == {"60um", "700um"}
    with pytest.raises(ValueError, match="no frame pixel endpoints"):
        wide.geometry.frame_axes_um(wide.shape)


def write_channel(root, name="se_test", *, shape=(2, 3), metadata=None):
    folder = root / "brass"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.tif"
    tifffile.imwrite(path, np.ones(shape, dtype=np.float32))
    if metadata is not None:
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


def test_missing_sidecar_is_actionable(tmp_path):
    path = write_channel(tmp_path)
    with pytest.raises(FileNotFoundError, match=path.stem):
        load_sample("brass", tmp_path)


def test_duplicate_format_headers_must_match(tmp_path):
    path = write_channel(tmp_path, metadata={"units": "a.u."})
    np.save(path.with_suffix(".npy"), np.ones((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="Inconsistent TIFF/NPY"):
        load_sample("brass", tmp_path)


@pytest.mark.parametrize(
    "metadata,error",
    [
        ({"shape": [3, 2]}, "shape disagrees"),
        ({"dtype": "uint8"}, "dtype disagrees"),
    ],
)
def test_sidecar_header_disagreement(tmp_path, metadata, error):
    write_channel(tmp_path, metadata=metadata)
    with pytest.raises(ValueError, match=error):
        load_sample("brass", tmp_path)


def test_read_only_unscaled_compressed_tiff(tmp_path):
    path = write_channel(tmp_path, metadata={"units": "a.u."})
    data = np.array([[1.25, np.nan, -2.0], [3, 4, 5]], dtype=np.float32)
    tifffile.imwrite(path, data, compression="deflate")
    channel = load_sample("brass", tmp_path)["se_test"]
    np.testing.assert_array_equal(channel.data, data)
    np.testing.assert_array_equal(channel.nan_mask, np.isnan(data))
    with pytest.raises(ValueError, match="read-only"):
        channel.data[0, 0] = 100


def test_sample_validation(tmp_path):
    with pytest.raises(ValueError, match="Unknown sample"):
        load_sample("../brass", tmp_path)
    with pytest.raises(FileNotFoundError, match="No wire sample folder"):
        load_sample("wire", tmp_path)
    (tmp_path / "brass").mkdir()
    with pytest.raises(FileNotFoundError, match="No TIFF/NumPy channels"):
        load_sample("brass", tmp_path)
