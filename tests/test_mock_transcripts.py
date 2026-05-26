from __future__ import annotations

import random

import pytest

from mock_service.agents import AGENT_SPECS, get_spec
from mock_service.transcripts import generate_call


@pytest.mark.parametrize("spec", AGENT_SPECS, ids=lambda s: s.name)
def test_force_qualified_true_passes_rule(spec) -> None:
    rng = random.Random(123)
    for _ in range(50):
        gen = generate_call(spec.name, rng=rng, force_qualified=True)
        qualified, _ = spec.qualify(gen.metadata)
        assert qualified is True


@pytest.mark.parametrize("spec", AGENT_SPECS, ids=lambda s: s.name)
def test_force_qualified_false_fails_rule(spec) -> None:
    rng = random.Random(7)
    for _ in range(50):
        gen = generate_call(spec.name, rng=rng, force_qualified=False)
        qualified, _ = spec.qualify(gen.metadata)
        assert qualified is False


@pytest.mark.parametrize("spec", AGENT_SPECS, ids=lambda s: s.name)
def test_transcript_mentions_lead_name(spec) -> None:
    rng = random.Random(1)
    gen = generate_call(spec.name, rng=rng, force_qualified=True)
    assert gen.lead_name in gen.transcript


def test_deterministic_with_same_seed() -> None:
    a = generate_call("sales_qualifier", rng=random.Random(99), force_qualified=True)
    b = generate_call("sales_qualifier", rng=random.Random(99), force_qualified=True)
    assert a.transcript == b.transcript
    assert a.metadata == b.metadata


def test_unknown_agent_raises() -> None:
    with pytest.raises(KeyError):
        generate_call("ghost", rng=random.Random(0), force_qualified=None)


def test_sales_transcript_mentions_budget_amount() -> None:
    # The judge depends on the transcript actually carrying the budget number.
    gen = generate_call(
        "sales_qualifier", rng=random.Random(2), force_qualified=True
    )
    assert f"${gen.metadata['budget_usd']:,}" in gen.transcript
