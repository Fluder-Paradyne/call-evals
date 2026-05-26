from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from mock_service.db import SessionLocal
from mock_service.main import create_app
from mock_service.seed import ensure_agents, generate_calls


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture()
def seeded() -> None:
    with SessionLocal() as session:
        ensure_agents(session)
        generate_calls(
            session=session,
            per_agent=8,
            qualified_ratio=0.5,
            days_back=3,
            seed=123,
        )
        session.commit()


def test_list_agents_returns_seeded_specs(client: TestClient, seeded: None) -> None:
    resp = client.get("/agents")
    assert resp.status_code == 200
    names = {a["name"] for a in resp.json()}
    assert names == {
        "sales_qualifier",
        "tech_recruiter",
        "real_estate_qualifier",
        "insurance_qualifier",
    }


def test_list_calls_basic(client: TestClient, seeded: None) -> None:
    resp = client.get("/calls", params={"limit": 100})
    assert resp.status_code == 200
    calls = resp.json()
    # 4 agents * 8 calls each = 32
    assert len(calls) == 32
    # lead_metadata must be decoded into a dict
    assert isinstance(calls[0]["lead_metadata"], dict)


def test_list_calls_filters_by_agent(client: TestClient, seeded: None) -> None:
    agents = client.get("/agents").json()
    sales_id = next(a["id"] for a in agents if a["name"] == "sales_qualifier")

    resp = client.get("/calls", params={"agent_id": sales_id, "limit": 100})
    assert resp.status_code == 200
    calls = resp.json()
    assert calls
    assert all(c["agent_id"] == sales_id for c in calls)


def test_list_calls_filters_by_qualified(client: TestClient, seeded: None) -> None:
    qualified = client.get("/calls", params={"qualified": "true", "limit": 100}).json()
    disqualified = client.get(
        "/calls", params={"qualified": "false", "limit": 100}
    ).json()
    assert qualified
    assert disqualified
    assert all(c["ai_qualified"] is True for c in qualified)
    assert all(c["ai_qualified"] is False for c in disqualified)
    # seeded with 50/50 split per agent
    assert len(qualified) == len(disqualified)


def test_list_calls_filters_by_time_range(client: TestClient, seeded: None) -> None:
    all_calls = client.get("/calls", params={"limit": 100}).json()
    # pick a midpoint timestamp from one of the calls
    midpoint = datetime.fromisoformat(all_calls[len(all_calls) // 2]["created_at"])

    older = client.get(
        "/calls", params={"until": midpoint.isoformat(), "limit": 100}
    ).json()
    newer = client.get(
        "/calls", params={"since": midpoint.isoformat(), "limit": 100}
    ).json()
    for c in older:
        assert datetime.fromisoformat(c["created_at"]) < midpoint
    for c in newer:
        assert datetime.fromisoformat(c["created_at"]) >= midpoint


def test_generate_endpoint_creates_calls(client: TestClient) -> None:
    resp = client.post(
        "/calls/generate",
        json={"per_agent": 3, "qualified_ratio": 1.0, "days_back": 0, "seed": 1},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["created"] == 12  # 4 agents * 3
    assert set(body["per_agent"]) == {
        "sales_qualifier",
        "tech_recruiter",
        "real_estate_qualifier",
        "insurance_qualifier",
    }

    # all calls should be ai_qualified=True since qualified_ratio=1.0
    calls = client.get("/calls", params={"limit": 100}).json()
    assert calls
    assert all(c["ai_qualified"] is True for c in calls)


def test_get_call_404(client: TestClient) -> None:
    resp = client.get("/calls/99999")
    assert resp.status_code == 404


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_seeded_calls_have_recent_timestamps(client: TestClient, seeded: None) -> None:
    calls = client.get("/calls", params={"limit": 100}).json()
    now = datetime.now(timezone.utc)
    for c in calls:
        ts = datetime.fromisoformat(c["created_at"])
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        assert now - timedelta(days=4) <= ts <= now + timedelta(seconds=5)
