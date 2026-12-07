"""Application settings, loaded from environment variables / the .env file."""
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider secrets. SecretStr hides the value in repr()/logs.
    # Empty defaults so Phase 1 (echo only) runs without any keys.
    deepgram_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    cartesia_api_key: SecretStr = SecretStr("")

    log_level: str = "INFO"
    ws_idle_timeout_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
