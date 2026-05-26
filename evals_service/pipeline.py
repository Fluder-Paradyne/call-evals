"""Daily evaluation pipeline.

Wires sampler -> judge -> classifier -> persistence -> report builder.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import sampler as sampler_mod
from .classifier import bucket
from .config import settings
from .db import session_scope
from .judge import Judge, JudgeVerdict, build_default_judge
from .mock_client import MockServiceClient, RemoteAgent, RemoteCall
from .models import EvalResult, EvalRun
from .reporter import build_report


logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    pass


def _judge_all(
    judge: Judge,
    pairs: list[tuple[RemoteAgent, RemoteCall]],
    concurrency: int,
) -> list[JudgeVerdict]:
    """Call the judge on each (agent, call), in parallel up to ``concurrency``.

    Order of returned verdicts matches the order of ``pairs``.
    """

    if not pairs:
        return []

    def _one(args: tuple[RemoteAgent, RemoteCall]) -> JudgeVerdict:
        agent, call = args
        return judge.evaluate(
            criteria=agent.qualification_criteria, transcript=call.transcript
        )

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(_one, pairs))


def run_evaluation(
    *,
    judge: Judge | None = None,
    client: MockServiceClient | None = None,
    sample_per_bucket: int | None = None,
    lookback_hours: int | None = None,
    now: datetime | None = None,
    seed: int | None = None,
    run_date: date | None = None,
) -> int:
    """Execute one evaluation run end-to-end. Returns the EvalRun id.

    The function manages its own DB session via ``session_scope`` so it can be
    called from the scheduler or an API handler with no extra plumbing.
    """

    now_ts = now or datetime.now(timezone.utc)
    rd = run_date or now_ts.date()
    per_bucket = sample_per_bucket or settings.sample_per_bucket
    lookback = lookback_hours or settings.lookback_hours

    owns_client = client is None
    if client is None:
        client = MockServiceClient()

    owns_judge = judge is None
    if judge is None:
        judge = build_default_judge()

    try:
        with session_scope() as session:
            run = EvalRun(
                run_date=rd,
                status="running",
                sample_size_per_bucket=per_bucket,
                started_at=now_ts,
            )
            session.add(run)
            session.flush()
            run_id = run.id

        try:
            sampling = sampler_mod.sample(
                client=client,
                lookback_hours=lookback,
                per_bucket=per_bucket,
                now=now_ts,
                seed=seed,
            )
            pairs = sampling.all_calls
            logger.info(
                "Run %d: sampled %d calls across %d buckets",
                run_id,
                len(pairs),
                len(sampling.buckets),
            )
            verdicts = _judge_all(
                judge=judge, pairs=pairs, concurrency=settings.judge_concurrency
            )

            with session_scope() as session:
                for (agent, call), verdict in zip(pairs, verdicts, strict=True):
                    b = bucket(call.ai_qualified, verdict.qualified)
                    session.add(
                        EvalResult(
                            run_id=run_id,
                            mock_call_id=call.id,
                            agent_id=agent.id,
                            agent_name=agent.name,
                            ai_qualified=call.ai_qualified,
                            judge_qualified=verdict.qualified,
                            judge_reasoning=verdict.reasoning,
                            bucket=b,
                        )
                    )
                run = session.get(EvalRun, run_id)
                assert run is not None
                run.total_evaluated = len(pairs)

            with session_scope() as session:
                build_report(session, run_id)
                run = session.get(EvalRun, run_id)
                assert run is not None
                run.status = "completed"
                run.completed_at = datetime.now(timezone.utc)

            return run_id

        except Exception as e:
            logger.exception("Evaluation run %d failed", run_id)
            with session_scope() as session:
                run = session.get(EvalRun, run_id)
                if run is not None:
                    run.status = "failed"
                    run.error = f"{type(e).__name__}: {e}"
                    run.completed_at = datetime.now(timezone.utc)
            raise PipelineError(str(e)) from e
    finally:
        if owns_client:
            client.close()
        # owns_judge currently unused (no resources to close), kept for clarity.
        del owns_judge


def latest_completed_run_id(session: Session) -> int | None:
    stmt = (
        select(EvalRun.id)
        .where(EvalRun.status == "completed")
        .order_by(EvalRun.completed_at.desc())
        .limit(1)
    )
    return session.scalar(stmt)
