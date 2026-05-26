from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import get_session
from .models import EvalReport, EvalResult, EvalRun
from .pipeline import run_evaluation
from .schemas import EvalReportRead, EvalResultRead, EvalRunRead, TriggerRunResponse


router = APIRouter()


@router.post("/runs:trigger", response_model=TriggerRunResponse)
def trigger_run(session: Session = Depends(get_session)) -> TriggerRunResponse:
    run_id = run_evaluation()
    run = session.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=500, detail="run vanished after creation")
    return TriggerRunResponse(
        run_id=run.id, status=run.status, total_evaluated=run.total_evaluated
    )


@router.get("/runs", response_model=list[EvalRunRead])
def list_runs(
    limit: int = 50, session: Session = Depends(get_session)
) -> list[EvalRun]:
    stmt = select(EvalRun).order_by(EvalRun.started_at.desc()).limit(limit)
    return list(session.scalars(stmt).all())


@router.get("/runs/{run_id}", response_model=EvalRunRead)
def get_run(run_id: int, session: Session = Depends(get_session)) -> EvalRun:
    run = session.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return run


@router.get("/runs/{run_id}/results", response_model=list[EvalResultRead])
def get_run_results(
    run_id: int, session: Session = Depends(get_session)
) -> list[EvalResult]:
    if session.get(EvalRun, run_id) is None:
        raise HTTPException(status_code=404, detail="run not found")
    stmt = select(EvalResult).where(EvalResult.run_id == run_id).order_by(EvalResult.id)
    return list(session.scalars(stmt).all())


@router.get("/reports/{run_date}", response_model=EvalReportRead)
def get_report_by_date(
    run_date: date, session: Session = Depends(get_session)
) -> EvalReport:
    # Return the most recent successful report for the date.
    stmt = (
        select(EvalReport)
        .where(EvalReport.run_date == run_date)
        .order_by(EvalReport.created_at.desc())
        .limit(1)
    )
    report = session.scalar(stmt)
    if report is None:
        raise HTTPException(status_code=404, detail="no report for that date")
    return report


@router.get("/reports/{run_date}/markdown")
def get_report_markdown(run_date: date, session: Session = Depends(get_session)) -> Response:
    stmt = (
        select(EvalReport)
        .where(EvalReport.run_date == run_date)
        .order_by(EvalReport.created_at.desc())
        .limit(1)
    )
    report = session.scalar(stmt)
    if report is None:
        raise HTTPException(status_code=404, detail="no report for that date")
    return Response(content=report.summary_markdown, media_type="text/markdown")
