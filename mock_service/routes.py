from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import get_session
from .models import Agent, Call
from .schemas import AgentRead, CallRead, GenerateRequest, GenerateResponse
from .seed import generate_calls


router = APIRouter()


@router.get("/agents", response_model=list[AgentRead])
def list_agents(session: Session = Depends(get_session)) -> list[Agent]:
    return list(session.scalars(select(Agent).order_by(Agent.id)).all())


@router.get("/agents/{agent_id}", response_model=AgentRead)
def get_agent(agent_id: int, session: Session = Depends(get_session)) -> Agent:
    agent = session.get(Agent, agent_id)
    if agent is None:
        raise HTTPException(status_code=404, detail="agent not found")
    return agent


@router.get("/calls", response_model=list[CallRead])
def list_calls(
    agent_id: int | None = Query(default=None),
    qualified: bool | None = Query(default=None),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=10_000),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> list[Call]:
    stmt = select(Call)
    if agent_id is not None:
        stmt = stmt.where(Call.agent_id == agent_id)
    if qualified is not None:
        stmt = stmt.where(Call.ai_qualified == qualified)
    if since is not None:
        stmt = stmt.where(Call.created_at >= since)
    if until is not None:
        stmt = stmt.where(Call.created_at < until)
    stmt = stmt.order_by(Call.created_at.desc()).limit(limit).offset(offset)
    return list(session.scalars(stmt).all())


@router.get("/calls/{call_id}", response_model=CallRead)
def get_call(call_id: int, session: Session = Depends(get_session)) -> Call:
    call = session.get(Call, call_id)
    if call is None:
        raise HTTPException(status_code=404, detail="call not found")
    return call


@router.post("/calls/generate", response_model=GenerateResponse)
def generate(
    req: GenerateRequest,
    session: Session = Depends(get_session),
) -> GenerateResponse:
    counts = generate_calls(
        session=session,
        per_agent=req.per_agent,
        qualified_ratio=req.qualified_ratio,
        days_back=req.days_back,
        seed=req.seed,
    )
    session.commit()
    return GenerateResponse(created=sum(counts.values()), per_agent=counts)
