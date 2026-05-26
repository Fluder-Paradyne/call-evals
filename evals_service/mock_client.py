"""HTTP client for the mock service.

The evals service treats the mock service as a black box; this client wraps
the ``/agents`` and ``/calls`` endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from .config import settings


@dataclass
class RemoteAgent:
    id: int
    name: str
    domain: str
    qualification_criteria: str


@dataclass
class RemoteCall:
    id: int
    agent_id: int
    lead_name: str
    lead_metadata: dict[str, Any]
    transcript: str
    ai_qualified: bool
    ai_reasoning: str
    created_at: str  # raw ISO string from the mock service


class MockServiceClient:
    """Sync httpx wrapper. Sync is fine since the daily job runs in a thread."""

    def __init__(
        self,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._base_url = (base_url or settings.mock_service_url).rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self._base_url, timeout=timeout)
        if not self._owns_client and not str(self._client.base_url):
            # Allow a pre-built client without a base_url (e.g. respx-mounted).
            pass

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "MockServiceClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def list_agents(self) -> list[RemoteAgent]:
        resp = self._get("/agents")
        return [
            RemoteAgent(
                id=a["id"],
                name=a["name"],
                domain=a["domain"],
                qualification_criteria=a["qualification_criteria"],
            )
            for a in resp.json()
        ]

    def list_calls(
        self,
        *,
        agent_id: int,
        qualified: bool | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 1000,
    ) -> list[RemoteCall]:
        params: dict[str, Any] = {"agent_id": agent_id, "limit": limit}
        if qualified is not None:
            params["qualified"] = "true" if qualified else "false"
        if since is not None:
            params["since"] = since.isoformat()
        if until is not None:
            params["until"] = until.isoformat()
        resp = self._get("/calls", params=params)
        return [
            RemoteCall(
                id=c["id"],
                agent_id=c["agent_id"],
                lead_name=c["lead_name"],
                lead_metadata=c["lead_metadata"],
                transcript=c["transcript"],
                ai_qualified=c["ai_qualified"],
                ai_reasoning=c["ai_reasoning"],
                created_at=c["created_at"],
            )
            for c in resp.json()
        ]

    def _get(self, path: str, **kwargs: Any) -> httpx.Response:
        if self._owns_client:
            resp = self._client.get(path, **kwargs)
        else:
            # Pre-built clients (in tests) typically have a base_url already.
            resp = self._client.get(path, **kwargs)
        resp.raise_for_status()
        return resp
