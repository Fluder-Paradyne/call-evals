"""Synthetic transcript and lead metadata generation.

For each agent we generate plausible lead metadata (which the rule-based agent
will then qualify) and a matching transcript that explicitly mentions the
critical fields so an LLM-as-judge can reach the same verdict from the text
alone.

The functions accept a ``random.Random`` instance so callers can seed the
generator deterministically (useful in tests).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .agents import LeadMetadata


_FIRST_NAMES = [
    "Alex", "Priya", "Sam", "Jordan", "Mei", "Carlos", "Aisha", "Diego",
    "Hiro", "Fatima", "Noah", "Olivia", "Rahul", "Sara", "Theo", "Yuki",
]
_LAST_NAMES = [
    "Patel", "Garcia", "Kim", "Smith", "Nguyen", "Brown", "Khan", "Singh",
    "Lopez", "Schmidt", "Tanaka", "Cohen", "Mehta", "Davis", "Rossi",
]

_SKILLS = ["Go", "Python", "Kubernetes", "React", "Rust", "Java", "SQL"]
_CITIES = ["Austin", "Berlin", "Bangalore", "Toronto", "Singapore", "London"]
_INDUSTRIES = ["SaaS", "fintech", "healthcare", "retail", "logistics"]


@dataclass
class GeneratedCall:
    lead_name: str
    metadata: LeadMetadata
    transcript: str


def _name(rng: random.Random) -> str:
    return f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"


def _sales_call(rng: random.Random, force_qualified: bool | None) -> GeneratedCall:
    name = _name(rng)
    industry = rng.choice(_INDUSTRIES)
    if force_qualified is True:
        budget = rng.randint(10_000, 200_000)
        decision_maker = True
    elif force_qualified is False:
        # Disqualify by either low budget, not decision maker, or both.
        case = rng.choice(["low_budget", "not_dm", "both"])
        budget = (
            rng.randint(500, 9_999) if case in ("low_budget", "both") else rng.randint(10_000, 200_000)
        )
        decision_maker = case == "low_budget"
    else:
        budget = rng.randint(500, 200_000)
        decision_maker = rng.choice([True, False])

    role = "VP of Engineering" if decision_maker else "engineering manager"
    dm_phrase = (
        "I make the final call on this purchase"
        if decision_maker
        else "I'd need to loop in my VP before signing anything"
    )

    transcript = (
        f"Agent: Hi {name}, thanks for jumping on the call today.\n"
        f"{name}: Happy to chat.\n"
        f"Agent: Can you tell me a bit about your role at the company?\n"
        f"{name}: Sure, I'm a {role} at a {industry} company.\n"
        f"Agent: Great. What kind of budget have you allocated for this initiative?\n"
        f"{name}: We've earmarked about ${budget:,} for the year.\n"
        f"Agent: And just to confirm, would you be the one signing off on this?\n"
        f"{name}: {dm_phrase}.\n"
        f"Agent: Got it, thanks for the clarity {name}."
    )
    metadata: LeadMetadata = {
        "budget_usd": budget,
        "decision_maker": decision_maker,
        "industry": industry,
        "role": role,
    }
    return GeneratedCall(lead_name=name, metadata=metadata, transcript=transcript)


def _tech_recruiter_call(
    rng: random.Random, force_qualified: bool | None
) -> GeneratedCall:
    name = _name(rng)
    required_skill = rng.choice(_SKILLS)
    if force_qualified is True:
        years = rng.randint(3, 15)
        has_skill = True
    elif force_qualified is False:
        case = rng.choice(["low_years", "no_skill", "both"])
        years = rng.randint(0, 2) if case in ("low_years", "both") else rng.randint(3, 15)
        has_skill = case == "low_years"
    else:
        years = rng.randint(0, 15)
        has_skill = rng.choice([True, False])

    skill_phrase = (
        f"Yes, I've been working with {required_skill} for several years"
        if has_skill
        else f"I haven't really worked with {required_skill} before"
    )

    transcript = (
        f"Recruiter: Hi {name}, thanks for taking the time today.\n"
        f"{name}: Of course.\n"
        f"Recruiter: How many years of software engineering experience do you have?\n"
        f"{name}: About {years} years total.\n"
        f"Recruiter: This role needs strong {required_skill} skills. Have you worked with it?\n"
        f"{name}: {skill_phrase}.\n"
        f"Recruiter: Thanks {name}, that's really helpful."
    )
    metadata: LeadMetadata = {
        "years_experience": years,
        "has_required_skill": has_skill,
        "required_skill": required_skill,
    }
    return GeneratedCall(lead_name=name, metadata=metadata, transcript=transcript)


def _real_estate_call(
    rng: random.Random, force_qualified: bool | None
) -> GeneratedCall:
    name = _name(rng)
    city = rng.choice(_CITIES)
    if force_qualified is True:
        budget = rng.randint(200_000, 1_500_000)
        timeline = rng.randint(1, 6)
    elif force_qualified is False:
        case = rng.choice(["low_budget", "long_timeline", "both"])
        budget = (
            rng.randint(50_000, 199_000)
            if case in ("low_budget", "both")
            else rng.randint(200_000, 1_500_000)
        )
        timeline = (
            rng.randint(7, 24)
            if case in ("long_timeline", "both")
            else rng.randint(1, 6)
        )
    else:
        budget = rng.randint(50_000, 1_500_000)
        timeline = rng.randint(1, 24)

    transcript = (
        f"Agent: Hi {name}, good to connect.\n"
        f"{name}: Likewise.\n"
        f"Agent: What area are you looking in?\n"
        f"{name}: Mostly {city}.\n"
        f"Agent: And what budget are you working with?\n"
        f"{name}: We can stretch up to about ${budget:,}.\n"
        f"Agent: Great. What's your timeline for closing?\n"
        f"{name}: We're hoping to close in roughly {timeline} months.\n"
        f"Agent: Thanks {name}, I'll send some listings."
    )
    metadata: LeadMetadata = {
        "budget_usd": budget,
        "timeline_months": timeline,
        "city": city,
    }
    return GeneratedCall(lead_name=name, metadata=metadata, transcript=transcript)


def _insurance_call(
    rng: random.Random, force_qualified: bool | None
) -> GeneratedCall:
    name = _name(rng)
    if force_qualified is True:
        has_dependents = True
        income = rng.randint(50_000, 250_000)
    elif force_qualified is False:
        case = rng.choice(["no_dependents", "low_income", "both"])
        has_dependents = case == "low_income"
        income = (
            rng.randint(15_000, 49_000)
            if case in ("low_income", "both")
            else rng.randint(50_000, 250_000)
        )
    else:
        has_dependents = rng.choice([True, False])
        income = rng.randint(15_000, 250_000)

    dependents_phrase = (
        "Yes, I have two kids who depend on me financially"
        if has_dependents
        else "No, it's just me - no dependents"
    )

    transcript = (
        f"Agent: Hi {name}, thanks for calling about life insurance.\n"
        f"{name}: Hi.\n"
        f"Agent: Do you have any dependents we should plan for?\n"
        f"{name}: {dependents_phrase}.\n"
        f"Agent: Got it. And what's your approximate annual income?\n"
        f"{name}: I make around ${income:,} a year.\n"
        f"Agent: Thanks, that helps me put together the right plan."
    )
    metadata: LeadMetadata = {
        "has_dependents": has_dependents,
        "annual_income_usd": income,
    }
    return GeneratedCall(lead_name=name, metadata=metadata, transcript=transcript)


_GENERATORS = {
    "sales_qualifier": _sales_call,
    "tech_recruiter": _tech_recruiter_call,
    "real_estate_qualifier": _real_estate_call,
    "insurance_qualifier": _insurance_call,
}


def generate_call(
    agent_name: str,
    rng: random.Random,
    force_qualified: bool | None = None,
) -> GeneratedCall:
    """Generate a synthetic call for the given agent.

    ``force_qualified`` lets the caller pin the ground-truth outcome (used by
    seeding and ``/calls/generate`` to control label distribution). Pass
    ``None`` for purely random.
    """

    try:
        fn = _GENERATORS[agent_name]
    except KeyError as e:
        raise KeyError(f"No transcript generator for agent {agent_name!r}") from e
    return fn(rng, force_qualified)
