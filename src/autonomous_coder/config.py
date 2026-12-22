"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


SupportedProvider = Literal[
    "openai",
    "openai_compatible",
    "anthropic",
    "google",
    "ollama",
    "azure_openai",
]


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    llm_provider: SupportedProvider = Field(default="openai")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_request_timeout: int = Field(default=90, ge=5, le=600)

    openai_api_key: str | None = Field(default=None)
    openai_base_url: str | None = Field(default=None)

    anthropic_api_key: str | None = Field(default=None)
    google_api_key: str | None = Field(default=None)
    ollama_base_url: str = Field(default="http://localhost:11434/v1")

    azure_openai_endpoint: str | None = Field(default=None)
    azure_openai_api_key: str | None = Field(default=None)
    azure_openai_deployment: str | None = Field(default=None)
    azure_openai_api_version: str = Field(default="2024-08-01-preview")

    # Docker sandbox security & resource settings
    docker_sandbox_image: str = Field(default="autonomous-coder-sandbox:latest")
    sandbox_timeout_seconds: int = Field(default=10, ge=1, le=120)
    sandbox_memory_limit: str = Field(default="256m")
    sandbox_cpu_period: int = Field(default=100000)
    sandbox_cpu_quota: int = Field(default=50000)  # 0.5 CPU core
    sandbox_pids_limit: int = Field(default=64, ge=8, le=512)
    sandbox_tmpfs_size: str = Field(default="64m")
    sandbox_user: str = Field(default="1000:1000")

    # Workflow defaults
    default_max_debug_retries: int = Field(default=3, ge=0, le=10)
    require_human_approval: bool = Field(default=False)

    # Persistence & Backend
    sqlite_db_path: str = Field(default="./data/autonomous_coder.db")
    backend_host: str = Field(default="127.0.0.1")
    backend_port: int = Field(default=8000)
    backend_url: str = Field(default="http://127.0.0.1:8000")

    @property
    def resolved_db_path(self) -> Path:
        path = Path(self.sqlite_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
