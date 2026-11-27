"""Runtime settings, validated by pydantic-settings.

Values come from environment variables or the git-ignored ``.env`` (template: ``.env.example``,
kept in sync by the ``doc-check-env-vars`` pre-commit hook).
"""

from pathlib import Path

from pydantic import HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    # SolarEdge telemetry endpoint incl. access token (provider offline since 2025; provenance only)
    se_api_url: HttpUrl


class Paths(BaseSettings):
    """Machine-specific locations of sibling repositories used read-only by some experiments.

    Defaults are relative to the working directory (the repo root under ``make experiment``); override them in
    ``.env`` when the siblings live elsewhere, e.g. when running from a linked worktree.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    # The author's safeband package (adaptive-interpretable-ad), temporal scorer of the d5sb/jam experiments
    safeband_repo: Path = Path("../adaptive-interpretable-ad")
    # ReShift / ODMD change-point repo (odmd-subid-cpd), temporal layer of the d5rs/mtrs experiments
    reshift_repo: Path = Path("../odmd-subid-cpd")
    # River fork that safeband imports
    river_fork: Path = Path("../river")
