from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPOSITORY_ROOT / "backend" / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    google_cloud_project: str | None = None
    google_cloud_location: str = "global"
    google_genai_use_enterprise: bool = True
    daily_usd_cap: float = Field(default=15.0, gt=0)

    sqlite_path: Path = REPOSITORY_ROOT / "data" / "neuroroute.db"
    artifacts_dir: Path = REPOSITORY_ROOT / "data" / "artifacts"
    eval_results_path: Path = (
        REPOSITORY_ROOT / "eval" / "results" / "pareto_summary.json"
    )
    fastembed_cache_dir: Path = REPOSITORY_ROOT / ".cache" / "fastembed"
    static_dir: Path = REPOSITORY_ROOT / "frontend" / "dist"


@lru_cache
def get_settings() -> Settings:
    return Settings()
