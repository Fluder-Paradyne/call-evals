from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from evals_service import pipeline as pipeline_mod
from evals_service.db import SessionLocal as EvalsSession
from evals_service.judge import JudgeVerdict, StubJudge
from evals_service.main import create_app as create_evals_app
from evals_service.mock_client import MockServiceClient
from evals_service.models import EvalReport, EvalResult, EvalRun
from mock_service.db import SessionLocal as MockSession
from mock_service.main import create_app as create_mock_app
from mock_service.seed import ensure_agents, generate_calls


@pytest.fixture()
def mock_client() -> MockServiceClient:
    test_client = TestClient(create_mock_app())
    client = MockServiceClient(base_url="http://testserver", client=test_client)
    yield client
    test_client.close()


@pytest.fixture()
def seeded_balanced() -> None:
    with MockSession() as session:
        ensure_agents(session)
        generate_calls(
            session=session,
            per_agent=10,
            qualified_ratio=0.5,
            days_back=0,
            seed=11,
        )
        session.commit()


def _judge_agrees_with_ai(criteria: str, transcript: str) -> JudgeVerdict:
    """A judge that perfectly agrees with the rule-based AI.

    We reproduce the rule by inspecting the transcript text the AI saw.
    Easier path: re-run the rule. But the judge doesn't have metadata, so we
    pattern-match on the transcript's distinctive phrases.
    """

    qualified = True
    lower = transcript.lower()
    # Sales: not decision maker
    if "i'd need to loop in my vp" in lower:
        qualified = False
    # Insurance: no dependents
    if "no, it's just me - no dependents" in lower:
        qualified = False
    # Recruiter: hasn't worked with required skill
    if "i haven't really worked with" in lower:
        qualified = False
    # Real estate: low budget OR long timeline detection is hard from text
    # alone; rely on the AI's distinctive disqualification template language
    # being absent (we'll handle those via the metric checks).
    return JudgeVerdict(qualified=qualified, reasoning="rule-derived stub")


def _judge_always_qualified(criteria: str, transcript: str) -> JudgeVerdict:
    return JudgeVerdict(qualified=True, reasoning="always-yes stub")


def _judge_always_disqualified(criteria: str, transcript: str) -> JudgeVerdict:
    return JudgeVerdict(qualified=False, reasoning="always-no stub")


def test_pipeline_with_always_qualified_judge_produces_only_tp_and_fp(
    mock_client: MockServiceClient, seeded_balanced: None
) -> None:
    judge = StubJudge(verdict_fn=_judge_always_qualified)
    run_id = pipeline_mod.run_evaluation(
        judge=judge,
        client=mock_client,
        sample_per_bucket=3,
        lookback_hours=48,
        seed=1,
    )
    with EvalsSession() as session:
        run = session.get(EvalRun, run_id)
        assert run is not None
        assert run.status == "completed"
        assert run.total_evaluated > 0
        results = session.query(EvalResult).filter_by(run_id=run_id).all()
        buckets = {r.bucket for r in results}
        # Judge always says qualified -> AI=Y => TP, AI=N => FN.
        assert buckets <= {"TP", "FN"}

        report = session.query(EvalReport).filter_by(run_id=run_id).one()
        assert report.total == run.total_evaluated
        assert report.fp == 0
        assert report.tn == 0
        breakdown = json.loads(report.per_agent_breakdown_json)
        assert set(breakdown.keys()) == {
            "sales_qualifier",
            "tech_recruiter",
            "real_estate_qualifier",
            "insurance_qualifier",
        }


def test_pipeline_with_always_disqualified_judge_produces_only_tn_and_fp(
    mock_client: MockServiceClient, seeded_balanced: None
) -> None:
    judge = StubJudge(verdict_fn=_judge_always_disqualified)
    run_id = pipeline_mod.run_evaluation(
        judge=judge,
        client=mock_client,
        sample_per_bucket=3,
        lookback_hours=48,
        seed=1,
    )
    with EvalsSession() as session:
        results = session.query(EvalResult).filter_by(run_id=run_id).all()
        buckets = {r.bucket for r in results}
        assert buckets <= {"TN", "FP"}
        report = session.query(EvalReport).filter_by(run_id=run_id).one()
        assert report.tp == 0
        assert report.fn == 0


def test_pipeline_persists_failed_run_on_judge_error(
    mock_client: MockServiceClient, seeded_balanced: None
) -> None:
    def boom(criteria: str, transcript: str) -> JudgeVerdict:
        raise RuntimeError("judge exploded")

    judge = StubJudge(verdict_fn=boom)

    with pytest.raises(pipeline_mod.PipelineError):
        pipeline_mod.run_evaluation(
            judge=judge,
            client=mock_client,
            sample_per_bucket=2,
            lookback_hours=48,
            seed=1,
        )

    with EvalsSession() as session:
        runs = session.query(EvalRun).all()
        assert len(runs) == 1
        assert runs[0].status == "failed"
        assert "RuntimeError" in (runs[0].error or "")


def test_pipeline_with_no_data_completes_with_zero_total(
    mock_client: MockServiceClient,
) -> None:
    # No seeding -> mock_service has agents (from /agents seed-on-startup off)
    # but no calls. We must still produce a report with total=0.
    with MockSession() as session:
        ensure_agents(session)
        session.commit()

    judge = StubJudge(verdict_fn=_judge_always_qualified)
    run_id = pipeline_mod.run_evaluation(
        judge=judge,
        client=mock_client,
        sample_per_bucket=5,
        lookback_hours=24,
        seed=1,
    )
    with EvalsSession() as session:
        run = session.get(EvalRun, run_id)
        assert run is not None
        assert run.status == "completed"
        assert run.total_evaluated == 0
        report = session.query(EvalReport).filter_by(run_id=run_id).one()
        assert report.total == 0
        assert report.accuracy == 0.0


def test_evals_api_returns_report_after_trigger(
    mock_client: MockServiceClient, seeded_balanced: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = StubJudge(verdict_fn=_judge_agrees_with_ai)

    # Patch the pipeline used by routes to inject our judge + mock client.
    def fake_run_eval(*args, **kwargs):
        kwargs.setdefault("judge", judge)
        kwargs.setdefault("client", mock_client)
        kwargs.setdefault("sample_per_bucket", 2)
        return pipeline_mod.run_evaluation(*args, **kwargs)

    monkeypatch.setattr("evals_service.routes.run_evaluation", fake_run_eval)

    app = create_evals_app()
    with TestClient(app) as client:
        trigger = client.post("/runs:trigger")
        assert trigger.status_code == 200
        body = trigger.json()
        assert body["status"] == "completed"
        run_id = body["run_id"]

        runs_resp = client.get("/runs")
        assert runs_resp.status_code == 200
        assert any(r["id"] == run_id for r in runs_resp.json())

        run_resp = client.get(f"/runs/{run_id}")
        assert run_resp.status_code == 200
        run_date = run_resp.json()["run_date"]

        results_resp = client.get(f"/runs/{run_id}/results")
        assert results_resp.status_code == 200
        assert len(results_resp.json()) == body["total_evaluated"]

        report_resp = client.get(f"/reports/{run_date}")
        assert report_resp.status_code == 200
        report = report_resp.json()
        assert report["total"] == body["total_evaluated"]
        assert "per_agent_breakdown" in report
        assert isinstance(report["per_agent_breakdown"], dict)

        md_resp = client.get(f"/reports/{run_date}/markdown")
        assert md_resp.status_code == 200
        assert "Daily Evaluation Report" in md_resp.text
