from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from evals_service import sampler as sampler_mod
from evals_service.mock_client import MockServiceClient
from mock_service.db import SessionLocal as MockSessionLocal
from mock_service.main import create_app as create_mock_app
from mock_service.seed import ensure_agents, generate_calls


@pytest.fixture()
def mock_client_against_real_app() -> MockServiceClient:
    # FastAPI TestClient subclasses httpx.Client and routes via ASGI directly,
    # so we can hand it to MockServiceClient unchanged.
    test_client = TestClient(create_mock_app())
    client = MockServiceClient(base_url="http://testserver", client=test_client)
    yield client
    test_client.close()


def _seed(per_agent: int, qualified_ratio: float, days_back: int) -> None:
    with MockSessionLocal() as session:
        ensure_agents(session)
        generate_calls(
            session=session,
            per_agent=per_agent,
            qualified_ratio=qualified_ratio,
            days_back=days_back,
            seed=7,
        )
        session.commit()


def test_sample_returns_one_bucket_per_agent_per_label(
    mock_client_against_real_app: MockServiceClient,
) -> None:
    _seed(per_agent=20, qualified_ratio=0.5, days_back=0)

    result = sampler_mod.sample(
        client=mock_client_against_real_app,
        lookback_hours=48,
        per_bucket=5,
        seed=1,
    )

    # 4 agents x 2 labels = 8 buckets.
    assert len(result.buckets) == 8

    # Each bucket has up to per_bucket calls.
    for b in result.buckets:
        assert len(b.calls) <= 5
        for c in b.calls:
            assert c.ai_qualified is b.qualified
            assert c.agent_id == b.agent.id


def test_sample_underflow_uses_all_available(
    mock_client_against_real_app: MockServiceClient,
) -> None:
    # Only 2 calls per agent (1 qualified + 1 disqualified roughly), but we ask for 5 per bucket.
    _seed(per_agent=2, qualified_ratio=0.5, days_back=0)

    result = sampler_mod.sample(
        client=mock_client_against_real_app,
        lookback_hours=48,
        per_bucket=5,
        seed=1,
    )

    for b in result.buckets:
        assert len(b.calls) <= 1  # at most 1 per (agent, label) given seeding


def test_sample_respects_lookback_window(
    mock_client_against_real_app: MockServiceClient,
) -> None:
    # Spread calls across 10 days; lookback of 1h should return 0 (since seeds are >= 0 sec ago,
    # but uniformly spread up to 10 days back).
    _seed(per_agent=20, qualified_ratio=0.5, days_back=10)
    # Force "now" into the future-ish so the lookback window is well-defined.
    now = datetime.now(timezone.utc) + timedelta(seconds=1)

    long_result = sampler_mod.sample(
        client=mock_client_against_real_app,
        lookback_hours=24 * 30,
        per_bucket=5,
        now=now,
        seed=1,
    )
    long_total = sum(len(b.calls) for b in long_result.buckets)
    assert long_total > 0

    # A super-narrow window should yield far fewer calls (often 0).
    narrow = sampler_mod.sample(
        client=mock_client_against_real_app,
        lookback_hours=1,
        per_bucket=5,
        now=datetime.now(timezone.utc) - timedelta(days=20),
        seed=1,
    )
    assert sum(len(b.calls) for b in narrow.buckets) == 0


def test_all_calls_flatten(mock_client_against_real_app: MockServiceClient) -> None:
    _seed(per_agent=4, qualified_ratio=0.5, days_back=0)
    result = sampler_mod.sample(
        client=mock_client_against_real_app,
        lookback_hours=48,
        per_bucket=3,
        seed=42,
    )
    flat = result.all_calls
    assert len(flat) == sum(len(b.calls) for b in result.buckets)
