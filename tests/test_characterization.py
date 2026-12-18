from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from corr_microscopy.characterization import (
    brass_envelope,
    compare_wire_heights,
    eds_object,
    peak_window,
    segment_brass,
    wire_overview_target,
)
from corr_microscopy.io import load_sample
from corr_microscopy.planner import native_membership
from corr_microscopy.polymer import classify_stiffness
from corr_microscopy.registration import build_reference_grid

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


def test_registered_brass_envelope():
    brass = local_sample("brass")
    se = brass["sem_secondary_electron"]
    grid = build_reference_grid(se)
    registration = next(
        doc
        for key, doc in brass.documents.items()
        if key.endswith("/cross_modal_registration.json")
    )
    xy = tuple(map(int, registration["afm_to_sem"]["anchor_sem_xy_pixels"]))
    core, rim, band = segment_brass(se.data, xy, grid.pixel_size_um)
    assert core.any() and rim.any() and band.any() and not (core & rim).any()
    feature = brass_envelope(core | rim)
    assert ndi.label(feature)[1] == 1 and feature[core | rim].all()
    cu, zn = (brass[f"eds_{e}_element_map"] for e in ("Cu", "Zn"))
    footprint = native_membership(feature, grid, build_reference_grid(cu))
    patch = eds_object(cu.data, zn.data)
    shift = np.subtract(ndi.center_of_mass(footprint), ndi.center_of_mass(patch))
    moved = ndi.shift(patch, shift, order=0)
    assert (footprint & moved).sum() > (footprint & patch).sum()
    assert 2 * (footprint & moved).sum() / (
        footprint.sum() + moved.sum()
    ) == pytest.approx(0.75, abs=0.01)


def test_polymer_classes_preserve_scan_disagreement():
    polymer = local_sample("polymer")
    for area, expected in (("fine", 0.90), ("broad", 0.77)):
        pair = [
            polymer[f"{area}_area/SEM_BSD_AFM/fire_stiffness_{d}"]
            for d in ("trace", "retrace")
        ]
        labels, iou, filtered, thresholds = classify_stiffness(pair)
        assert iou == pytest.approx(expected, abs=0.01)
        first, second = [z < t for z, t in zip(filtered, thresholds)]
        assert np.array_equal(labels == 0, first != second)
        assert np.array_equal(labels == 1, first & second)
        assert np.array_equal(labels == 2, ~first & ~second)


def test_brass_envelope_fills_holes_without_losing_pixels():
    mask = np.zeros((48, 48), bool)
    mask[10:30, 10:30] = True
    mask[16:19, 16:19] = False
    envelope = brass_envelope(mask, 2)
    assert envelope[mask].all() and envelope[17, 17]


def test_wire_raster_similarity_is_distinct_from_stage_alignment():
    wire = local_sample("wire")
    height = compare_wire_heights(wire)
    assert height.detail_r > 0.98
    assert abs(height.coordinate_r) < 0.1
    target = wire_overview_target(wire)
    assert target.target_xy == (817, 500)
    assert target.stage_points_um[0] == pytest.approx((299.49, 779.11), abs=0.02)
