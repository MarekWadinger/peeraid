"""Runtime settings, validated by pydantic-settings.

Values come from environment variables or the git-ignored ``.env`` (template: ``.env.example``,
kept in sync by the ``doc-check-env-vars`` pre-commit hook).
"""

from pydantic import HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    # SolarEdge telemetry endpoint incl. access token (provider offline since 2025; provenance only)
    se_api_url: HttpUrl
