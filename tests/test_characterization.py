from pathlib import Path

import numpy as np
import pytest

from corr_microscopy.characterization import (
    brass_dip_overlap_counts,
    compare_wire_heights,
    locate_brass_dip,
    measure_brass_domains,
    measure_polymer_patches,
    peak_window,
    wire_overview_target,
)
from corr_microscopy.io import load_sample

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def local_sample(name):
    if not (RAW / name).is_dir():
        pytest.skip(f"Local {name} dataset has not been extracted")
    return load_sample(name, RAW)


def test_peak_window_removes_a_linear_continuum():
    energy = np.arange(0, 10, 0.01)
    weights = peak_window(energy, 8.04)
    spectrum = 7 + 0.25 * energy
    spectrum[np.argmin(np.abs(energy - 8.04))] += 100
    assert weights @ spectrum == pytest.approx(100)


def test_brass_dips_remain_separate_under_one_sample_shifts():
    brass = local_sample("brass")
    domains = measure_brass_domains(brass)
    for element in ("Cu", "Zn"):
        dip = locate_brass_dip(
            brass[f"eds_{element}_element_map"], domains.inclusion, domains.grid
        )
        assert dip.distance_um == pytest.approx(2.62, abs=0.02)
        assert (
            brass_dip_overlap_counts(dip, domains.inclusion, domains.grid) == (0,) * 5
        )
    lower, higher = domains.band_k_ratios
    assert len(lower) == len(higher) == 3
    assert max(lower) < min(higher)


def test_polymer_stiffness_check_uses_repeated_adhesion_patches():
    polymer = local_sample("polymer")
    for area, expected in (("fine", 59), ("broad", 13)):
        result = measure_polymer_patches(polymer, area)
        stiffness = result.contrasts["Stiffness (stored)"]
        assert stiffness.shape == (expected, 2)
        assert (stiffness < 0).all()


def test_wire_raster_similarity_is_distinct_from_stage_alignment():
    wire = local_sample("wire")
    height = compare_wire_heights(wire)
    assert height.detail_r > 0.98
    assert abs(height.coordinate_r) < 0.1
    target = wire_overview_target(wire)
    assert target.target_xy == (817, 500)
    assert target.stage_points_um[0] == pytest.approx((299.49, 779.11), abs=0.02)
