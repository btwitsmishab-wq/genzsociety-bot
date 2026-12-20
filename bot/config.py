from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    bot_token: str = Field(..., alias="BOT_TOKEN")
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")
    database_path: str = Field(default="data/chatbot.db", alias="DATABASE_PATH")

    # Telegram global cap is ~30 msg/s; stay safely below at 27 msg/s
    global_messages_per_second: float = Field(default=27.0, alias="GLOBAL_MESSAGES_PER_SECOND")
    user_rate_limit_count: int = Field(default=5, alias="USER_RATE_LIMIT_COUNT")
    user_rate_limit_window_seconds: float = Field(default=5.0, alias="USER_RATE_LIMIT_WINDOW_SECONDS")
    search_cooldown_seconds: float = Field(default=2.0, alias="SEARCH_COOLDOWN_SECONDS")

    reports_to_auto_ban: int = Field(default=5, alias="REPORTS_TO_AUTO_BAN")
    allow_media_relay: bool = Field(default=True, alias="ALLOW_MEDIA_RELAY")
    allow_links_relay: bool = Field(default=False, alias="ALLOW_LINKS_RELAY")

    admin_ids_raw: str = Field(default="", alias="ADMIN_IDS")

    @field_validator("redis_url", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def admin_ids(self) -> set[int]:
        """Parse comma-separated admin Telegram user IDs."""
        ids: set[int] = set()
        for part in self.admin_ids_raw.split(","):
            part = part.strip()
            if part.isdigit():
                ids.add(int(part))
        return ids


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
