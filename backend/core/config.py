"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings validated at startup via Pydantic."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NexusAI"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_v1_prefix: str = "/api/v1"

    allowed_origins: str = (
        "http://127.0.0.1:5500,http://localhost:5500,"
        "http://127.0.0.1:3000,http://localhost:3000"
    )

    log_level: str = "INFO"
    data_dir: str = "backend/data"
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)
    allowed_upload_extensions: tuple[str, ...] = (".csv",)
    preview_row_limit: int = Field(default=10, ge=1, le=100)
    max_profile_rows: int = Field(default=100_000, ge=100, le=5_000_000)
    max_profile_columns: int = Field(default=200, ge=1, le=2_000)
    max_train_rows: int = Field(default=50_000, ge=20, le=100_000)
    max_ohe_categories: int = Field(default=50, ge=2, le=500)

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the maximum permitted upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        """Return the directory path used for storing uploaded datasets."""
        return Path(self.data_dir) / "uploads"

    @property
    def models_dir(self) -> Path:
        """Return the directory path used for storing trained ML models."""
        return Path(self.data_dir) / "models"

    @property
    def cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so env parsing happens once."""
    return Settings()

