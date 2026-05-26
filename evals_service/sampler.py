"""Stratified sampling across agents x ai_qualified buckets.

Given a list of agents and a time window, returns up to ``per_bucket`` calls
from each (agent, ai_qualified) combination. Sampling within each bucket is
random (controlled by ``seed`` for tests) so we don't always evaluate the same
calls when there are more than ``per_bucket`` in the window.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .mock_client import MockServiceClient, RemoteAgent, RemoteCall


@dataclass
class SampledBucket:
    agent: RemoteAgent
    qualified: bool
    calls: list[RemoteCall]


@dataclass
class SamplingResult:
    since: datetime
    until: datetime
    per_bucket: int
    buckets: list[SampledBucket]

    @property
    def all_calls(self) -> list[tuple[RemoteAgent, RemoteCall]]:
        flat: list[tuple[RemoteAgent, RemoteCall]] = []
        for b in self.buckets:
            for c in b.calls:
                flat.append((b.agent, c))
        return flat


def _sample_bucket(
    client: MockServiceClient,
    agent: RemoteAgent,
    qualified: bool,
    since: datetime,
    until: datetime,
    per_bucket: int,
    rng: random.Random,
) -> SampledBucket:
    # We over-fetch (limit=per_bucket * 10, capped) and then sample down so
    # the daily job doesn't always grade the same N most-recent calls.
    fetch_limit = max(per_bucket * 10, per_bucket)
    candidates = client.list_calls(
        agent_id=agent.id,
        qualified=qualified,
        since=since,
        until=until,
        limit=fetch_limit,
    )
    if len(candidates) <= per_bucket:
        chosen = list(candidates)
    else:
        chosen = rng.sample(candidates, per_bucket)
    return SampledBucket(agent=agent, qualified=qualified, calls=chosen)


def sample(
    client: MockServiceClient,
    *,
    lookback_hours: int,
    per_bucket: int,
    now: datetime | None = None,
    seed: int | None = None,
) -> SamplingResult:
    """Pull a stratified sample across all known agents.

    For each agent we sample ``per_bucket`` qualified + ``per_bucket``
    disqualified calls from the last ``lookback_hours``. If a bucket has fewer
    than ``per_bucket`` calls available, all of them are included
    (underflow is fine - it just means smaller signal that day).
    """

    until = now or datetime.now(timezone.utc)
    since = until - timedelta(hours=lookback_hours)
    rng = random.Random(seed)
    agents = client.list_agents()

    buckets: list[SampledBucket] = []
    for agent in agents:
        for qualified in (True, False):
            buckets.append(
                _sample_bucket(
                    client=client,
                    agent=agent,
                    qualified=qualified,
                    since=since,
                    until=until,
                    per_bucket=per_bucket,
                    rng=rng,
                )
            )

    return SamplingResult(
        since=since, until=until, per_bucket=per_bucket, buckets=buckets
    )
