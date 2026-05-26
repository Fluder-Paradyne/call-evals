from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from evals_service.judge import (
    JudgeVerdict,
    OpenAIJudge,
    StubJudge,
    _parse_verdict,
    build_default_judge,
)


def test_parse_verdict_valid() -> None:
    v = _parse_verdict('{"qualified": true, "reasoning": "ok"}')
    assert v.qualified is True
    assert v.reasoning == "ok"


def test_parse_verdict_missing_qualified() -> None:
    with pytest.raises(ValueError):
        _parse_verdict('{"reasoning": "no verdict"}')


def test_parse_verdict_bad_json() -> None:
    with pytest.raises(ValueError):
        _parse_verdict("not json")


def test_stub_judge_with_callable() -> None:
    judge = StubJudge(
        verdict_fn=lambda criteria, transcript: JudgeVerdict(
            qualified="qualified-trigger" in transcript, reasoning="from stub"
        )
    )
    yes = judge.evaluate(criteria="x", transcript="here is the qualified-trigger word")
    no = judge.evaluate(criteria="x", transcript="boring transcript")
    assert yes.qualified is True
    assert no.qualified is False
    assert yes.reasoning == "from stub"


def test_stub_judge_default_heuristic() -> None:
    judge = StubJudge()
    v = judge.evaluate(
        criteria="x", transcript="No, it's just me - no dependents."
    )
    assert v.qualified is False
    v2 = judge.evaluate(criteria="x", transcript="Everything looks great")
    assert v2.qualified is True


def test_build_default_judge_stub_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals_service import config as cfg

    monkeypatch.setattr(cfg.settings, "judge_provider", "stub")
    judge = build_default_judge()
    assert isinstance(judge, StubJudge)


def test_build_default_judge_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals_service import config as cfg

    monkeypatch.setattr(cfg.settings, "judge_provider", "wat")
    with pytest.raises(ValueError):
        build_default_judge()


def test_openai_judge_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    # We don't import openai for the test; instead we build the judge then
    # swap its internal client for a Mock so retry logic runs without IO.
    from evals_service import config as cfg

    monkeypatch.setattr(cfg.openai_settings, "openai_api_key", "test-key")
    monkeypatch.setattr(cfg.settings, "judge_max_retries", 2)

    judge = OpenAIJudge()

    mock_completion = MagicMock()

    class Boom(Exception):
        pass

    good = MagicMock()
    good.choices = [
        MagicMock(message=MagicMock(content=json.dumps({"qualified": True, "reasoning": "y"})))
    ]
    mock_completion.create.side_effect = [Boom("transient"), good]
    judge._client = MagicMock()  # type: ignore[attr-defined]
    judge._client.chat = MagicMock()
    judge._client.chat.completions = mock_completion

    monkeypatch.setattr("evals_service.judge.time.sleep", lambda *a, **k: None)

    v = judge.evaluate(criteria="c", transcript="t")
    assert v.qualified is True
    assert v.reasoning == "y"
    assert mock_completion.create.call_count == 2


def test_openai_judge_gives_up_after_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals_service import config as cfg

    monkeypatch.setattr(cfg.openai_settings, "openai_api_key", "test-key")
    monkeypatch.setattr(cfg.settings, "judge_max_retries", 1)

    judge = OpenAIJudge()
    mock_completion = MagicMock()
    mock_completion.create.side_effect = RuntimeError("nope")
    judge._client = MagicMock()  # type: ignore[attr-defined]
    judge._client.chat = MagicMock()
    judge._client.chat.completions = mock_completion

    monkeypatch.setattr("evals_service.judge.time.sleep", lambda *a, **k: None)

    with pytest.raises(RuntimeError):
        judge.evaluate(criteria="c", transcript="t")
    assert mock_completion.create.call_count == 2  # 1 retry => 2 attempts total


def test_openai_judge_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals_service import config as cfg

    monkeypatch.setattr(cfg.openai_settings, "openai_api_key", None)
    with pytest.raises(RuntimeError):
        OpenAIJudge()
