
"""Severity classification tests for CanalGuard AI."""

import math

import pytest

from src.assessment.severity import (
    COVERAGE_MARGIN,
    MINOR_MAX_RATIO,
    MODERATE_MAX_RATIO,
    classify_severity,
)


# ============================================================
# CLEARLY INSIDE A BAND
# ============================================================

def test_clearly_minor_is_stable():
    result = classify_severity(0.02)

    assert result["severity"] == "minor"

    # 0.02 - 0.07 dips below zero and is clamped to 0.0.
    assert result["lower_bound"] == 0.0

    assert result["upper_bound"] == pytest.approx(0.09)


def test_clearly_moderate_is_stable():
    result = classify_severity(0.28)

    assert result["severity"] == "moderate"

    assert result["lower_bound"] == pytest.approx(0.21)

    assert result["upper_bound"] == pytest.approx(0.35)


def test_clearly_severe_is_stable():
    result = classify_severity(0.60)

    assert result["severity"] == "severe"

    assert result["lower_bound"] == pytest.approx(0.53)

    assert result["upper_bound"] == pytest.approx(0.67)


# ============================================================
# BOUNDARY STRADDLING
# ============================================================

def test_minor_moderate_boundary_is_inconclusive():
    result = classify_severity(0.15)

    # Lower bound is minor, upper bound is moderate.
    assert result["lower_bound"] < MINOR_MAX_RATIO

    assert result["upper_bound"] > MINOR_MAX_RATIO

    assert result["severity"] == "inconclusive"


def test_moderate_severe_boundary_is_inconclusive():
    result = classify_severity(0.40)

    # Lower bound is moderate, upper bound is severe.
    assert result["lower_bound"] <= MODERATE_MAX_RATIO

    assert result["upper_bound"] > MODERATE_MAX_RATIO

    assert result["severity"] == "inconclusive"


# ============================================================
# RANGE EXTREMES
# ============================================================

def test_zero_ratio_has_no_severity():
    """Nothing detected is not a minor defect — it is the absence of a finding."""

    result = classify_severity(0.0)

    assert result["severity"] is None

    assert result["reason"] == "no_coverage"

    assert result["lower_bound"] == 0.0

    assert result["coverage_ratio"] == 0.0


def test_full_ratio_is_severe():
    result = classify_severity(1.0)

    assert result["severity"] == "severe"

    assert result["lower_bound"] == pytest.approx(0.93)

    # The upper bound may exceed 1.0; it is not clamped.
    assert result["upper_bound"] == pytest.approx(1.07)


def test_lower_bound_never_goes_negative():
    for ratio in (0.0, 0.01, 0.05, 0.069, 0.07):

        result = classify_severity(ratio)

        assert result["lower_bound"] >= 0.0


# ============================================================
# RESULT SHAPE
# ============================================================

def test_result_reports_inputs_and_margin():
    result = classify_severity(0.28)

    assert set(result) == {
        "severity",
        "coverage_ratio",
        "lower_bound",
        "upper_bound",
        "margin",
    }

    assert result["coverage_ratio"] == pytest.approx(0.28)

    assert result["margin"] == pytest.approx(COVERAGE_MARGIN)


# ============================================================
# VALIDATION
# ============================================================

def test_negative_ratio_is_rejected():
    with pytest.raises(ValueError):

        classify_severity(-0.01)


def test_negative_ratio_just_below_zero_is_rejected():
    with pytest.raises(ValueError):

        classify_severity(-1e-12)


def test_ambiguous_ratio_is_rejected():
    with pytest.raises(ValueError):

        classify_severity(None)


@pytest.mark.parametrize(
    "ratio",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):

        classify_severity(ratio)


def test_ratio_above_one_is_rejected():
    with pytest.raises(ValueError):

        classify_severity(1.01)


def test_float_roundoff_above_one_is_accepted():
    # 1.0 + 1e-12 is within the documented 1e-9 tolerance.
    result = classify_severity(1.0 + 1e-12)

    assert result["severity"] == "severe"

    assert math.isfinite(result["upper_bound"])
