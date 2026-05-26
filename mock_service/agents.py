"""Rule-based qualification agents used by the mock service.

Each agent has a name, a domain, a plain-English ``qualification_criteria``
string (also fed verbatim to the LLM-as-judge), the metadata keys it expects,
and a pure ``qualify`` function that takes the lead metadata and returns
``(ai_qualified, ai_reasoning)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


LeadMetadata = dict[str, Any]
QualifyFn = Callable[[LeadMetadata], tuple[bool, str]]


@dataclass(frozen=True)
class AgentSpec:
    name: str
    domain: str
    qualification_criteria: str
    qualify: QualifyFn


def _sales_qualify(meta: LeadMetadata) -> tuple[bool, str]:
    budget = int(meta.get("budget_usd", 0))
    decision_maker = bool(meta.get("decision_maker", False))
    if budget >= 10_000 and decision_maker:
        return True, (
            f"Lead has budget ${budget:,} (>= $10,000) and is the decision maker."
        )
    reasons: list[str] = []
    if budget < 10_000:
        reasons.append(f"budget ${budget:,} is below $10,000")
    if not decision_maker:
        reasons.append("lead is not the decision maker")
    return False, "Disqualified because " + " and ".join(reasons) + "."


def _tech_recruiter_qualify(meta: LeadMetadata) -> tuple[bool, str]:
    years = int(meta.get("years_experience", 0))
    has_skill = bool(meta.get("has_required_skill", False))
    if years >= 3 and has_skill:
        return True, (
            f"Candidate has {years} years of experience (>= 3) and the required skill."
        )
    reasons: list[str] = []
    if years < 3:
        reasons.append(f"only {years} years of experience (< 3)")
    if not has_skill:
        reasons.append("does not have the required skill")
    return False, "Disqualified because " + " and ".join(reasons) + "."


def _real_estate_qualify(meta: LeadMetadata) -> tuple[bool, str]:
    budget = int(meta.get("budget_usd", 0))
    timeline = int(meta.get("timeline_months", 99))
    if budget >= 200_000 and timeline <= 6:
        return True, (
            f"Buyer has budget ${budget:,} (>= $200,000) and timeline of "
            f"{timeline} months (<= 6)."
        )
    reasons: list[str] = []
    if budget < 200_000:
        reasons.append(f"budget ${budget:,} is below $200,000")
    if timeline > 6:
        reasons.append(f"timeline {timeline} months is beyond 6")
    return False, "Disqualified because " + " and ".join(reasons) + "."


def _insurance_qualify(meta: LeadMetadata) -> tuple[bool, str]:
    has_dependents = bool(meta.get("has_dependents", False))
    income = int(meta.get("annual_income_usd", 0))
    if has_dependents and income >= 50_000:
        return True, (
            f"Lead has dependents and annual income ${income:,} (>= $50,000)."
        )
    reasons: list[str] = []
    if not has_dependents:
        reasons.append("lead has no dependents")
    if income < 50_000:
        reasons.append(f"income ${income:,} is below $50,000")
    return False, "Disqualified because " + " and ".join(reasons) + "."


AGENT_SPECS: list[AgentSpec] = [
    AgentSpec(
        name="sales_qualifier",
        domain="sales",
        qualification_criteria=(
            "A lead is QUALIFIED if and only if BOTH of the following hold: "
            "(1) annual budget is at least USD 10,000, and "
            "(2) the lead is the decision maker. "
            "Otherwise the lead is DISQUALIFIED."
        ),
        qualify=_sales_qualify,
    ),
    AgentSpec(
        name="tech_recruiter",
        domain="recruiting",
        qualification_criteria=(
            "A candidate is QUALIFIED if and only if BOTH of the following hold: "
            "(1) the candidate has at least 3 years of relevant experience, and "
            "(2) the candidate has the required technical skill. "
            "Otherwise the candidate is DISQUALIFIED."
        ),
        qualify=_tech_recruiter_qualify,
    ),
    AgentSpec(
        name="real_estate_qualifier",
        domain="real_estate",
        qualification_criteria=(
            "A buyer is QUALIFIED if and only if BOTH of the following hold: "
            "(1) the buyer has a budget of at least USD 200,000, and "
            "(2) the buyer wants to purchase within 6 months. "
            "Otherwise the buyer is DISQUALIFIED."
        ),
        qualify=_real_estate_qualify,
    ),
    AgentSpec(
        name="insurance_qualifier",
        domain="insurance",
        qualification_criteria=(
            "A lead is QUALIFIED if and only if BOTH of the following hold: "
            "(1) the lead has dependents, and "
            "(2) the lead has an annual income of at least USD 50,000. "
            "Otherwise the lead is DISQUALIFIED."
        ),
        qualify=_insurance_qualify,
    ),
]


def get_spec(name: str) -> AgentSpec:
    for spec in AGENT_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"Unknown agent: {name}")
