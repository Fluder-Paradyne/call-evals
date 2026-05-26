from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, field_validator


class EvalRunRead(BaseModel):
    id: int
    run_date: date
    status: str
    sample_size_per_bucket: int
    total_evaluated: int
    started_at: datetime
    completed_at: datetime | None
    error: str | None

    model_config = {"from_attributes": True}


class EvalResultRead(BaseModel):
    id: int
    run_id: int
    mock_call_id: int
    agent_id: int
    agent_name: str
    ai_qualified: bool
    judge_qualified: bool
    judge_reasoning: str
    bucket: str
    created_at: datetime

    model_config = {"from_attributes": True}


class EvalReportRead(BaseModel):
    id: int
    run_id: int
    run_date: date
    total: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    per_agent_breakdown: dict[str, Any]
    summary_markdown: str
    created_at: datetime

    model_config = {"from_attributes": True}

    @field_validator("per_agent_breakdown", mode="before")
    @classmethod
    def _decode(cls, v: Any) -> Any:
        if isinstance(v, str):
            return json.loads(v)
        return v


class TriggerRunResponse(BaseModel):
    run_id: int
    status: str
    total_evaluated: int
