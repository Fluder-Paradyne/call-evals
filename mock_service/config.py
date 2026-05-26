from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class MockSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOCK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./mock.db"
    seed_on_startup: bool = True
    seed_calls_per_agent: int = 50
    seed_days_back: int = 7


settings = MockSettings()
