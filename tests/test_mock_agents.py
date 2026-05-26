from __future__ import annotations

import pytest

from mock_service.agents import AGENT_SPECS, get_spec


def test_all_specs_have_unique_names() -> None:
    names = [s.name for s in AGENT_SPECS]
    assert len(names) == len(set(names))
    assert {"sales_qualifier", "tech_recruiter", "real_estate_qualifier", "insurance_qualifier"} <= set(names)


def test_get_spec_raises_for_unknown() -> None:
    with pytest.raises(KeyError):
        get_spec("nope")


@pytest.mark.parametrize(
    "meta, expected",
    [
        ({"budget_usd": 10_000, "decision_maker": True}, True),
        ({"budget_usd": 50_000, "decision_maker": True}, True),
        ({"budget_usd": 9_999, "decision_maker": True}, False),
        ({"budget_usd": 50_000, "decision_maker": False}, False),
        ({"budget_usd": 0, "decision_maker": False}, False),
    ],
)
def test_sales_qualify(meta: dict, expected: bool) -> None:
    spec = get_spec("sales_qualifier")
    qualified, reasoning = spec.qualify(meta)
    assert qualified is expected
    assert reasoning


@pytest.mark.parametrize(
    "meta, expected",
    [
        ({"years_experience": 3, "has_required_skill": True}, True),
        ({"years_experience": 10, "has_required_skill": True}, True),
        ({"years_experience": 2, "has_required_skill": True}, False),
        ({"years_experience": 5, "has_required_skill": False}, False),
    ],
)
def test_tech_recruiter_qualify(meta: dict, expected: bool) -> None:
    spec = get_spec("tech_recruiter")
    assert spec.qualify(meta)[0] is expected


@pytest.mark.parametrize(
    "meta, expected",
    [
        ({"budget_usd": 200_000, "timeline_months": 6}, True),
        ({"budget_usd": 500_000, "timeline_months": 1}, True),
        ({"budget_usd": 199_999, "timeline_months": 3}, False),
        ({"budget_usd": 300_000, "timeline_months": 12}, False),
    ],
)
def test_real_estate_qualify(meta: dict, expected: bool) -> None:
    spec = get_spec("real_estate_qualifier")
    assert spec.qualify(meta)[0] is expected


@pytest.mark.parametrize(
    "meta, expected",
    [
        ({"has_dependents": True, "annual_income_usd": 50_000}, True),
        ({"has_dependents": True, "annual_income_usd": 100_000}, True),
        ({"has_dependents": False, "annual_income_usd": 100_000}, False),
        ({"has_dependents": True, "annual_income_usd": 30_000}, False),
    ],
)
def test_insurance_qualify(meta: dict, expected: bool) -> None:
    spec = get_spec("insurance_qualifier")
    assert spec.qualify(meta)[0] is expected
