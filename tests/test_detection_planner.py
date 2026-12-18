import numpy as np
import pytest

from corr_microscopy.detection import detect_candidates
from corr_microscopy.planner import follow_up, native_membership
from corr_microscopy.registration import ReferenceGrid


def test_screen_retains_interior_target_and_rejects_edge():
    rng = np.random.default_rng(42)
    se = rng.normal(size=(180, 180))
    se[80:90, 90:100] += 15
    se[:9, :9] += 15
    labels, targets = detect_candidates({"SE": se, "flat": np.zeros_like(se)})
    assert targets and targets[0].driver == "SE"
    x, y = targets[0].xy
    assert labels[y, x] == labels[85, 95] == targets[0].label
    assert labels[2, 2] == 0
    assert detect_candidates({"flat": np.ones((100, 100))})[1] == []


def test_native_centres_use_signed_coordinates_without_extrapolation():
    survey = ReferenceGrid((7, 7), np.eye(3))
    native = ReferenceGrid((4, 4), np.array([[-2, 0, 7], [0, 2, 1], [0, 0, 1]]))
    mask = np.zeros(survey.shape, dtype=bool)
    mask[1:4, 3:6] = True
    selected = native_membership(mask, survey, native)
    assert np.argwhere(selected).tolist() == [[0, 1], [0, 2], [1, 1], [1, 2]]


@pytest.mark.parametrize(
    "af,n,cube,action",
    [
        (0, 12, False, "AFM"),
        (1, 1, True, "finer"),
        (1, 12, True, "existing cube"),
        (1, 12, False, "paired target"),
    ],
)
def test_followup_reflects_available_evidence(af, n, cube, action):
    assert action in follow_up(af, n, has_cube=cube)[1]
