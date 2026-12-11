from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",  # also read the .env file
        extra="ignore",  # unknown keys in .env don't crash the app
        env_ignore_empty=True,  # KEY= (empty) counts as "not set" -> default is used
    )

    # Literal: anything other than dev/prod -> app refuses to start (fail fast)
    env: Literal["dev", "prod"] = "dev"
    log_level: str = "INFO"

    # None = "not configured"; the app still boots without these
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    anthropic_base_url: str | None = None
