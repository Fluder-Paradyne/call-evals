"""Pytest-wide setup.

Critical: this file MUST set service env vars before any service module is
imported. Conftest is loaded at the very start of collection, so setting env
here happens before any test module imports ``mock_service.*`` or
``evals_service.*``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


_TMPDIR = Path(tempfile.mkdtemp(prefix="call-evals-tests-"))

# Point both services at temp DBs and disable startup seed so each test gets a
# pristine schema (we recreate tables per test below).
os.environ.setdefault("MOCK_DATABASE_URL", f"sqlite:///{_TMPDIR / 'mock_test.db'}")
os.environ.setdefault("MOCK_SEED_ON_STARTUP", "false")

os.environ.setdefault("EVALS_DATABASE_URL", f"sqlite:///{_TMPDIR / 'evals_test.db'}")
os.environ.setdefault("EVALS_SCHEDULER_ENABLED", "false")
os.environ.setdefault("EVALS_MOCK_SERVICE_URL", "http://mock.local")
os.environ.setdefault("EVALS_JUDGE_PROVIDER", "stub")
os.environ.setdefault("OPENAI_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def _reset_mock_db():
    """Drop and recreate the mock-service schema between tests."""

    from mock_service.db import Base as MockBase, engine as mock_engine
    import mock_service.models  # noqa: F401 - ensure tables are registered

    MockBase.metadata.drop_all(bind=mock_engine)
    MockBase.metadata.create_all(bind=mock_engine)
    yield


@pytest.fixture(autouse=True)
def _reset_evals_db():
    """Drop and recreate the evals-service schema between tests.

    Imported lazily so tests that don't exercise the evals service can still
    run before that module exists.
    """

    try:
        from evals_service.db import Base as EvalsBase, engine as evals_engine
        import evals_service.models  # noqa: F401
    except ModuleNotFoundError:
        yield
        return

    EvalsBase.metadata.drop_all(bind=evals_engine)
    EvalsBase.metadata.create_all(bind=evals_engine)
    yield
