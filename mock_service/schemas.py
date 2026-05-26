from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class AgentRead(BaseModel):
    id: int
    name: str
    domain: str
    qualification_criteria: str
    created_at: datetime

    model_config = {"from_attributes": True}


class CallRead(BaseModel):
    id: int
    agent_id: int
    lead_name: str
    lead_metadata: dict[str, Any]
    transcript: str
    ai_qualified: bool
    ai_reasoning: str
    created_at: datetime

    model_config = {"from_attributes": True}

    @field_validator("lead_metadata", mode="before")
    @classmethod
    def _maybe_decode_json(cls, v: Any) -> Any:
        # Accept either an already-parsed dict or the raw JSON string from
        # ``Call.lead_metadata_json``.
        if isinstance(v, str):
            return json.loads(v)
        return v


class GenerateRequest(BaseModel):
    per_agent: int = Field(default=10, ge=1, le=1000)
    qualified_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    days_back: int = Field(default=0, ge=0, le=30)
    seed: int | None = None


class GenerateResponse(BaseModel):
    created: int
    per_agent: dict[str, int]
