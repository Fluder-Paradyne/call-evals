"""LLM-as-judge for re-evaluating call transcripts.

The ``Judge`` protocol has two implementations:

- ``OpenAIJudge`` - calls the OpenAI Chat Completions API with strict JSON
  output. Retries on transient errors.
- ``StubJudge`` - deterministic; used in tests and when running without an
  API key. By default it returns ``qualified=True`` for any transcript
  containing the lead-side phrase that indicates qualification, but tests
  typically substitute a callable that drives the verdict explicitly.

The judge prompt is intentionally short: criteria + transcript -> JSON.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from .config import openai_settings, settings


logger = logging.getLogger(__name__)


@dataclass
class JudgeVerdict:
    qualified: bool
    reasoning: str


class Judge(Protocol):
    def evaluate(self, *, criteria: str, transcript: str) -> JudgeVerdict: ...


SYSTEM_PROMPT = (
    "You are a strict evaluator of sales / recruiting / qualification calls. "
    "Given an agent's qualification criteria and a call transcript, decide "
    "whether the lead is QUALIFIED according to the criteria. "
    'Respond ONLY with JSON of the form '
    '{"qualified": <true|false>, "reasoning": "<one or two short sentences>"}.'
)


def _user_prompt(criteria: str, transcript: str) -> str:
    return (
        f"Qualification criteria:\n{criteria}\n\n"
        f"Transcript:\n{transcript}\n\n"
        'Respond with JSON only: {"qualified": bool, "reasoning": "..."}'
    )


class OpenAIJudge:
    """OpenAI-backed judge. Lazily imports the SDK so tests don't need it."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        from openai import OpenAI  # noqa: WPS433 - lazy import

        self._model = model or settings.openai_model
        self._timeout = timeout_seconds or settings.judge_timeout_seconds
        self._max_retries = (
            max_retries if max_retries is not None else settings.judge_max_retries
        )
        key = api_key or openai_settings.openai_api_key
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set; cannot use OpenAIJudge. "
                "Set EVALS_JUDGE_PROVIDER=stub to bypass."
            )
        self._client = OpenAI(api_key=key, timeout=self._timeout)

    def evaluate(self, *, criteria: str, transcript: str) -> JudgeVerdict:
        last_err: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": _user_prompt(criteria, transcript)},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                content = resp.choices[0].message.content or "{}"
                return _parse_verdict(content)
            except Exception as e:  # noqa: BLE001 - we want to retry on any transient
                last_err = e
                if attempt >= self._max_retries:
                    break
                backoff = 0.5 * (2**attempt)
                logger.warning(
                    "Judge call failed (attempt %d/%d), backing off %.2fs: %s",
                    attempt + 1,
                    self._max_retries + 1,
                    backoff,
                    e,
                )
                time.sleep(backoff)
        assert last_err is not None
        raise last_err


@dataclass
class StubJudge:
    """Deterministic judge for tests / no-API-key environments.

    By default copies the AI rule: looks for keywords in the transcript. The
    real test-time strategy is to override ``verdict_fn`` (e.g. a lambda that
    inspects the transcript and returns a fixed verdict).
    """

    verdict_fn: Callable[[str, str], JudgeVerdict] | None = None

    def evaluate(self, *, criteria: str, transcript: str) -> JudgeVerdict:
        if self.verdict_fn is not None:
            return self.verdict_fn(criteria, transcript)
        # Fallback heuristic: if the transcript contains a disqualifying phrase,
        # mark disqualified; otherwise qualified.
        lowered = transcript.lower()
        if "no, it's just me" in lowered or "below" in lowered or "haven't" in lowered:
            return JudgeVerdict(False, "stub heuristic: found disqualifying phrase")
        return JudgeVerdict(True, "stub heuristic: nothing disqualifying found")


def _parse_verdict(raw: str) -> JudgeVerdict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Judge returned non-JSON: {raw[:200]!r}") from e
    if "qualified" not in data:
        raise ValueError(f"Judge JSON missing 'qualified': {data}")
    return JudgeVerdict(
        qualified=bool(data["qualified"]),
        reasoning=str(data.get("reasoning", "")).strip(),
    )


def build_default_judge() -> Judge:
    """Factory selecting impl based on config."""

    provider = settings.judge_provider.lower()
    if provider == "stub":
        return StubJudge()
    if provider == "openai":
        return OpenAIJudge()
    raise ValueError(f"Unknown judge provider: {settings.judge_provider}")
