"""Build the daily evaluation report from persisted EvalResult rows."""

from __future__ import annotations

import json
from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from .classifier import Metrics, compute_metrics
from .models import (
    BUCKET_FN,
    BUCKET_FP,
    BUCKET_TN,
    BUCKET_TP,
    EvalReport,
    EvalResult,
    EvalRun,
)


def _agg_results(results: list[EvalResult]) -> Metrics:
    counts = {BUCKET_TP: 0, BUCKET_TN: 0, BUCKET_FP: 0, BUCKET_FN: 0}
    for r in results:
        counts[r.bucket] = counts.get(r.bucket, 0) + 1
    return compute_metrics(
        tp=counts[BUCKET_TP],
        tn=counts[BUCKET_TN],
        fp=counts[BUCKET_FP],
        fn=counts[BUCKET_FN],
    )


def _format_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_summary_markdown(
    run: EvalRun, overall: Metrics, per_agent: dict[str, Metrics]
) -> str:
    lines: list[str] = [
        f"# Daily Evaluation Report - {run.run_date.isoformat()}",
        "",
        f"Run id: {run.id}",
        f"Window: last 24h (lookback). Sample target per bucket: {run.sample_size_per_bucket}.",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total evaluated | {overall.total} |",
        f"| TP (Both Qualified) | {overall.tp} |",
        f"| TN (Both Disqualified) | {overall.tn} |",
        f"| FP (AI Qualified, Human Disqualified) | {overall.fp} |",
        f"| FN (AI Disqualified, Human Qualified) | {overall.fn} |",
        f"| Accuracy | {_format_pct(overall.accuracy)} |",
        f"| Precision | {_format_pct(overall.precision)} |",
        f"| Recall | {_format_pct(overall.recall)} |",
        f"| F1 | {_format_pct(overall.f1)} |",
        "",
        "## Per-agent",
        "",
        "| Agent | Total | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |",
        "| --- | ---:| ---:| ---:| ---:| ---:| ---:| ---:| ---:| ---:|",
    ]
    for name in sorted(per_agent.keys()):
        m = per_agent[name]
        lines.append(
            f"| {name} | {m.total} | {m.tp} | {m.tn} | {m.fp} | {m.fn} | "
            f"{_format_pct(m.accuracy)} | {_format_pct(m.precision)} | "
            f"{_format_pct(m.recall)} | {_format_pct(m.f1)} |"
        )
    return "\n".join(lines)


def build_report(session: Session, run_id: int) -> EvalReport:
    """Compute and persist the EvalReport for ``run_id``.

    Replaces any existing report for the same run.
    """

    run = session.get(EvalRun, run_id)
    if run is None:
        raise KeyError(f"EvalRun {run_id} not found")

    results = list(session.scalars(select(EvalResult).where(EvalResult.run_id == run_id)).all())

    overall = _agg_results(results)

    by_agent: dict[str, list[EvalResult]] = defaultdict(list)
    for r in results:
        by_agent[r.agent_name].append(r)
    per_agent_metrics = {name: _agg_results(rs) for name, rs in by_agent.items()}
    per_agent_payload = {name: m.to_dict() for name, m in per_agent_metrics.items()}

    summary = build_summary_markdown(run, overall, per_agent_metrics)

    existing = session.scalar(select(EvalReport).where(EvalReport.run_id == run_id))
    if existing is not None:
        session.delete(existing)
        session.flush()

    report = EvalReport(
        run_id=run.id,
        run_date=run.run_date,
        total=overall.total,
        tp=overall.tp,
        tn=overall.tn,
        fp=overall.fp,
        fn=overall.fn,
        accuracy=overall.accuracy,
        precision=overall.precision,
        recall=overall.recall,
        f1=overall.f1,
        per_agent_breakdown_json=json.dumps(per_agent_payload),
        summary_markdown=summary,
    )
    session.add(report)
    session.flush()
    return report
