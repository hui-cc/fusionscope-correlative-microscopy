from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from corr_microscopy.io import load_sample
from corr_microscopy.polymer import (
    Site,
    broad_sites,
    differences,
    electron_fields,
    fine_sites,
    probe_maps,
    register,
    step_test,
    supported_sites,
)


def test_offset_sign_and_missing_edges():
    ref = np.random.default_rng(42).normal(size=(500, 500))
    shifted = ndi.shift(ref, (24, -12), order=0)
    data, shift, (before, after) = register(ref, np.stack([shifted, shifted]))
    np.testing.assert_array_equal(shift, [24, -12])
    assert after > before and after > 0.9
    assert np.isnan(data[:, -24:]).all()
    np.testing.assert_allclose(data[0, :-24, 12:], ref[:-24, 12:])


def test_local_height_step_on_a_tilted_background():
    y, x = np.indices((30, 30))
    sites = [Site(x < 10, x > 20, x - 15)]
    pair = np.stack([x + y - h * (x > 20) for h in (7, 9)])
    assert (differences(pair, sites) > 0).all()
    np.testing.assert_allclose(step_test(pair, sites), [[-7, -9]])


def test_polymer_report_pairs():
    root = Path(__file__).resolve().parents[1] / "data/raw"
    if not (root / "polymer").is_dir():
        pytest.skip("Local polymer exports unavailable")
    sample = load_sample("polymer", root)
    refs = electron_fields(sample)
    fine = refs["fine"][0]
    candidates = {
        "fine": fine_sites(fine, np.ones_like(fine, dtype=bool)),
        "broad": broad_sites(),
    }
    aligned, checks = probe_maps(sample, refs)
    sites = supported_sites(candidates, aligned)
    assert all(after > before for _, (before, after) in checks.values())
    for area, count in (("fine", 23), ("broad", 9)):
        assert len(sites[area]) == count
        assert (differences(aligned[area]["fire_stiffness"], sites[area]) > 0).all()
        steps = differences(aligned[area]["afm_topography"], sites[area])
        assert (np.median(steps, axis=0) < 0).all()
