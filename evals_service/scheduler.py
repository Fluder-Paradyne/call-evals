"""APScheduler integration for the evals service.

Registers a daily cron job that calls :func:`run_evaluation`. Tests disable
the scheduler via ``EVALS_SCHEDULER_ENABLED=false`` and call the pipeline
function directly.
"""

from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from .config import settings
from .pipeline import run_evaluation


logger = logging.getLogger(__name__)


def _daily_job() -> None:
    try:
        run_id = run_evaluation()
        logger.info("Daily evaluation completed: run_id=%s", run_id)
    except Exception:
        logger.exception("Daily evaluation failed")


def start_scheduler() -> BackgroundScheduler | None:
    if not settings.scheduler_enabled:
        logger.info("Scheduler disabled by config; skipping start.")
        return None
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        _daily_job,
        CronTrigger(
            hour=settings.scheduler_cron_hour, minute=settings.scheduler_cron_minute
        ),
        id="daily_evaluation",
        replace_existing=True,
    )
    scheduler.start()
    logger.info(
        "Scheduler started: daily at %02d:%02d local",
        settings.scheduler_cron_hour,
        settings.scheduler_cron_minute,
    )
    return scheduler
