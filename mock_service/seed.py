"""Seeding and generation helpers for the mock service.

Used both at startup (to backfill historical calls so the daily evaluation has
something to work with) and by the ``POST /calls/generate`` endpoint.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from .agents import AGENT_SPECS, AgentSpec
from .models import Agent, Call
from .transcripts import generate_call


def ensure_agents(session: Session) -> dict[str, Agent]:
    """Insert any missing agents from ``AGENT_SPECS`` and return name -> Agent."""

    existing = {a.name: a for a in session.scalars(select(Agent)).all()}
    for spec in AGENT_SPECS:
        if spec.name in existing:
            continue
        agent = Agent(
            name=spec.name,
            domain=spec.domain,
            qualification_criteria=spec.qualification_criteria,
        )
        session.add(agent)
        existing[spec.name] = agent
    session.flush()
    return existing


def _create_call_for_spec(
    session: Session,
    agent: Agent,
    spec: AgentSpec,
    rng: random.Random,
    force_qualified: bool | None,
    created_at: datetime,
) -> Call:
    gen = generate_call(spec.name, rng=rng, force_qualified=force_qualified)
    ai_qualified, ai_reasoning = spec.qualify(gen.metadata)
    call = Call(
        agent_id=agent.id,
        lead_name=gen.lead_name,
        lead_metadata_json=json.dumps(gen.metadata),
        transcript=gen.transcript,
        ai_qualified=ai_qualified,
        ai_reasoning=ai_reasoning,
        created_at=created_at,
    )
    session.add(call)
    return call


def generate_calls(
    session: Session,
    per_agent: int,
    qualified_ratio: float = 0.5,
    days_back: int = 0,
    seed: int | None = None,
) -> dict[str, int]:
    """Generate ``per_agent`` calls for each known agent.

    Calls are spread uniformly across the last ``days_back`` days (0 = all now).
    ``qualified_ratio`` is the target fraction of qualified calls per agent.
    """

    rng = random.Random(seed)
    agents = ensure_agents(session)
    now = datetime.now(timezone.utc)
    counts: dict[str, int] = {}

    for spec in AGENT_SPECS:
        agent = agents[spec.name]
        n_qualified = int(round(per_agent * qualified_ratio))
        n_disqualified = per_agent - n_qualified
        forced: list[bool] = [True] * n_qualified + [False] * n_disqualified
        rng.shuffle(forced)
        for force in forced:
            offset_seconds = (
                rng.randint(0, max(1, days_back) * 24 * 3600) if days_back > 0 else 0
            )
            created_at = now - timedelta(seconds=offset_seconds)
            _create_call_for_spec(
                session=session,
                agent=agent,
                spec=spec,
                rng=rng,
                force_qualified=force,
                created_at=created_at,
            )
        counts[spec.name] = per_agent

    session.flush()
    return counts


def seed_if_empty(
    session: Session,
    per_agent: int,
    days_back: int,
) -> bool:
    """Run the startup seed only if the calls table is empty.

    Returns True if seeding happened, False otherwise.
    """

    ensure_agents(session)
    existing = session.scalar(select(Call.id).limit(1))
    if existing is not None:
        return False
    generate_calls(
        session=session,
        per_agent=per_agent,
        qualified_ratio=0.5,
        days_back=days_back,
        seed=42,
    )
    return True
