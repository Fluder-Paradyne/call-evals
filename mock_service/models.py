from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    domain: Mapped[str] = mapped_column(String(64), nullable=False)
    qualification_criteria: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    calls: Mapped[list["Call"]] = relationship(back_populates="agent")


class Call(Base):
    __tablename__ = "calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    agent_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("agents.id"), nullable=False, index=True
    )
    lead_name: Mapped[str] = mapped_column(String(128), nullable=False)
    # Stored as JSON-serialised text for portability across SQLite versions.
    lead_metadata_json: Mapped[str] = mapped_column(Text, nullable=False)
    transcript: Mapped[str] = mapped_column(Text, nullable=False)
    ai_qualified: Mapped[bool] = mapped_column(Boolean, nullable=False)
    ai_reasoning: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False, index=True
    )

    agent: Mapped[Agent] = relationship(back_populates="calls")

    @property
    def lead_metadata(self) -> dict[str, Any]:
        return json.loads(self.lead_metadata_json)

    __table_args__ = (
        # Composite indexes to make the daily stratified sampling cheap.
        # The evals service filters by (agent_id, ai_qualified, created_at >= since).
        Index("ix_calls_agent_created", "agent_id", "created_at"),
        Index(
            "ix_calls_agent_qualified_created",
            "agent_id",
            "ai_qualified",
            "created_at",
        ),
    )
