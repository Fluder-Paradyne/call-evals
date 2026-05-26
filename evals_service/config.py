from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class EvalsSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EVALS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./evals.db"
    mock_service_url: str = "http://localhost:8001"

    # Daily cron - hour and minute in local time
    scheduler_enabled: bool = True
    scheduler_cron_hour: int = 2
    scheduler_cron_minute: int = 0

    # Sampling controls
    sample_per_bucket: int = 10
    lookback_hours: int = 24

    # Judge controls
    judge_provider: str = "openai"  # "openai" | "stub"
    judge_concurrency: int = 5
    judge_timeout_seconds: float = 30.0
    judge_max_retries: int = 2
    openai_model: str = "gpt-4o-mini"


class OpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None


settings = EvalsSettings()
openai_settings = OpenAISettings()
