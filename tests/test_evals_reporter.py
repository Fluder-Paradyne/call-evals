from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pytest

from evals_service.db import SessionLocal
from evals_service.models import (
    BUCKET_FN,
    BUCKET_FP,
    BUCKET_TN,
    BUCKET_TP,
    EvalResult,
    EvalRun,
)
from evals_service.reporter import build_report


def _make_run(session, run_date: date = date(2026, 1, 1)) -> EvalRun:
    run = EvalRun(
        run_date=run_date,
        status="running",
        sample_size_per_bucket=10,
        started_at=datetime.now(timezone.utc),
    )
    session.add(run)
    session.flush()
    return run


def _add_result(
    session,
    run_id: int,
    agent_name: str,
    bucket: str,
    *,
    call_id: int,
    agent_id: int = 1,
) -> None:
    ai_qualified = bucket in (BUCKET_TP, BUCKET_FP)
    judge_qualified = bucket in (BUCKET_TP, BUCKET_FN)
    session.add(
        EvalResult(
            run_id=run_id,
            mock_call_id=call_id,
            agent_id=agent_id,
            agent_name=agent_name,
            ai_qualified=ai_qualified,
            judge_qualified=judge_qualified,
            judge_reasoning="test",
            bucket=bucket,
        )
    )


@pytest.fixture()
def session_with_run():
    with SessionLocal() as session:
        run = _make_run(session)
        session.commit()
        yield session, run


def test_build_report_aggregates_overall_and_per_agent(session_with_run) -> None:
    session, run = session_with_run
    # Agent A: 3 TP, 1 TN, 1 FP, 1 FN  (total 6)
    # Agent B: 2 TP, 2 TN, 0 FP, 0 FN  (total 4)
    plan = [
        ("agentA", BUCKET_TP),
        ("agentA", BUCKET_TP),
        ("agentA", BUCKET_TP),
        ("agentA", BUCKET_TN),
        ("agentA", BUCKET_FP),
        ("agentA", BUCKET_FN),
        ("agentB", BUCKET_TP),
        ("agentB", BUCKET_TP),
        ("agentB", BUCKET_TN),
        ("agentB", BUCKET_TN),
    ]
    for i, (name, b) in enumerate(plan):
        _add_result(session, run.id, name, b, call_id=i + 1, agent_id=1 if name == "agentA" else 2)
    session.commit()

    report = build_report(session, run.id)
    session.commit()

    assert report.total == 10
    assert (report.tp, report.tn, report.fp, report.fn) == (5, 3, 1, 1)
    assert report.accuracy == pytest.approx(8 / 10)
    assert report.precision == pytest.approx(5 / 6)
    assert report.recall == pytest.approx(5 / 6)

    breakdown = json.loads(report.per_agent_breakdown_json)
    assert set(breakdown.keys()) == {"agentA", "agentB"}
    assert breakdown["agentA"]["tp"] == 3
    assert breakdown["agentB"]["fp"] == 0
    assert breakdown["agentB"]["accuracy"] == pytest.approx(1.0)

    md = report.summary_markdown
    assert "Daily Evaluation Report" in md
    assert "agentA" in md and "agentB" in md
    assert "TP (Both Qualified)" in md


def test_build_report_replaces_existing(session_with_run) -> None:
    from evals_service.models import EvalReport

    session, run = session_with_run
    _add_result(session, run.id, "x", BUCKET_TP, call_id=1)
    session.commit()
    first = build_report(session, run.id)
    session.commit()
    assert first.total == 1

    # add more results and rebuild; old report should be replaced
    _add_result(session, run.id, "x", BUCKET_FP, call_id=2)
    session.commit()
    second = build_report(session, run.id)
    session.commit()

    assert second.total == 2
    reports = session.query(EvalReport).filter_by(run_id=run.id).all()
    assert len(reports) == 1


def test_build_report_missing_run() -> None:
    with SessionLocal() as session:
        with pytest.raises(KeyError):
            build_report(session, 99999)
