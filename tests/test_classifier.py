from __future__ import annotations

import pytest

from evals_service.classifier import bucket, compute_metrics
from evals_service.models import BUCKET_FN, BUCKET_FP, BUCKET_TN, BUCKET_TP


@pytest.mark.parametrize(
    "ai,judge,expected",
    [
        (True, True, BUCKET_TP),
        (False, False, BUCKET_TN),
        (True, False, BUCKET_FP),
        (False, True, BUCKET_FN),
    ],
)
def test_bucket_truth_table(ai: bool, judge: bool, expected: str) -> None:
    assert bucket(ai, judge) == expected


def test_compute_metrics_typical() -> None:
    m = compute_metrics(tp=8, tn=7, fp=2, fn=3)
    assert m.total == 20
    assert m.accuracy == pytest.approx((8 + 7) / 20)
    assert m.precision == pytest.approx(8 / 10)
    assert m.recall == pytest.approx(8 / 11)
    p, r = 8 / 10, 8 / 11
    assert m.f1 == pytest.approx(2 * p * r / (p + r))


def test_compute_metrics_zero_safe() -> None:
    m = compute_metrics(tp=0, tn=0, fp=0, fn=0)
    assert m.accuracy == 0.0
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0


def test_compute_metrics_perfect() -> None:
    m = compute_metrics(tp=5, tn=5, fp=0, fn=0)
    assert m.accuracy == 1.0
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0


def test_compute_metrics_no_positive_predictions() -> None:
    # AI says disqualified for everyone; some are actually qualified -> FN > 0, precision undefined -> 0.
    m = compute_metrics(tp=0, tn=5, fp=0, fn=5)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0
