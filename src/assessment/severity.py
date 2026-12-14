
"""Coverage-based severity classification for CanalGuard AI.

The measured pixel coverage of a defect is an estimate, not an exact value.
On DamSegment test data the mean absolute coverage error per frame is 0.072,
so a bare threshold comparison on the point estimate would flip a defect
between severity bands because of measurement noise alone.

Design notes:

1. Each band boundary is evaluated on an uncertainty interval around the
   measured ratio instead of on the ratio itself.  The interval is
   ``[ratio - COVERAGE_MARGIN, ratio + COVERAGE_MARGIN]``.
2. The lower bound is clamped at 0.0, because negative coverage is
   impossible even though the interval can dip below zero.
3. If both bounds land in the same band the classification is stable and
   that band is returned.  If the interval crosses a boundary the result is
   ``"inconclusive"`` and must not be read as a confident severity.
4. The bands are PROVISIONAL.  They are derived from the measured mean
   absolute coverage error of 0.072 on DamSegment test data and are not a
   structural safety certification.  Hidden damage cannot be ruled out by
   any coverage ratio.
"""

import math


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

MINOR_MAX_RATIO = 0.15

MODERATE_MAX_RATIO = 0.40

COVERAGE_MARGIN = 0.07


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_coverage_ratio(coverage_ratio):
    """Return a coverage ratio as a float, or raise ValueError."""

    try:

        ratio = float(coverage_ratio)

    except (TypeError, ValueError):

        raise ValueError(
            "Coverage ratio must be a finite number "
            "between 0 and 1."
        )

    if not math.isfinite(ratio):

        raise ValueError(
            "Coverage ratio must be a finite number "
            "between 0 and 1."
        )

    if ratio < 0:

        raise ValueError(
            "Coverage ratio cannot be negative."
        )

    if ratio > 1.0 + 1e-9:

        raise ValueError(
            "Coverage ratio cannot exceed 1.0."
        )

    return ratio


# ============================================================
# BAND ASSIGNMENT
# ============================================================

def classify_band(ratio):
    """Return the severity band a single coverage ratio falls in."""

    if ratio < MINOR_MAX_RATIO:

        return "minor"

    if ratio <= MODERATE_MAX_RATIO:

        return "moderate"

    return "severe"


# ============================================================
# SEVERITY CLASSIFICATION
# ============================================================

def classify_severity(coverage_ratio):
    """Classify a damage coverage ratio into a severity band.

    The bands are PROVISIONAL.  They come from a measured mean absolute
    coverage error of 0.072 on DamSegment test data, and they are not a
    safety certification.  A defect can be more severe than its visible
    footprint suggests.

    The measured margin is treated as an uncertainty interval
    ``[ratio - COVERAGE_MARGIN, ratio + COVERAGE_MARGIN]`` with the lower
    bound clamped at 0.0.  Both bounds must fall in the same band for a
    band to be returned; otherwise the result is ``"inconclusive"``.

    Args:
        coverage_ratio: Total damage coverage as a fraction of the frame.
            Must be finite, non-negative and at most 1.0 (a tolerance of
            1e-9 is allowed for floating point round-off).

    Returns:
        A dict with the ``severity`` label, the echo of the measured
        ``coverage_ratio``, the clamped ``lower_bound`` and ``upper_bound``
        of the uncertainty interval, and the ``margin`` used.

        ``severity`` is ``None`` when the ratio is exactly zero, because nothing
        was detected and there is no extent to grade. ``reason`` is
        ``"no_coverage"`` in that case and absent otherwise.

    Raises:
        ValueError: If the ratio is not finite, is negative, or exceeds 1.0
            by more than 1e-9.
    """

    ratio = validate_coverage_ratio(coverage_ratio)

    if ratio == 0.0:

        # Nothing was detected, so there is no defect whose extent could be graded.
        # Banding zero into ``minor`` made a clean frame read as a minor problem, which
        # is how a report ends up calling a clean canal damaged. No detection is not an
        # absent finding to be graded - it is the absence of a finding.
        return {
            "severity": None,
            "reason": "no_coverage",
            "coverage_ratio": 0.0,
            "lower_bound": 0.0,
            "upper_bound": COVERAGE_MARGIN,
            "margin": COVERAGE_MARGIN,
        }

    lower_bound = max(0.0, ratio - COVERAGE_MARGIN)

    upper_bound = ratio + COVERAGE_MARGIN

    lower_band = classify_band(lower_bound)

    upper_band = classify_band(upper_bound)

    if lower_band == upper_band:

        severity = lower_band

    else:

        severity = "inconclusive"

    return {
        "severity": severity,
        "coverage_ratio": ratio,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "margin": COVERAGE_MARGIN,
    }
