"""Application settings using Pydantic Settings."""

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys for LLM Providers
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None

    # Ollama configuration
    ollama_base_url: str = "http://localhost:11434"

    # Application Settings
    database_url: str = "sqlite:///data/autoeval.db"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8765

    @property
    def db_path(self) -> Path:
        """Get database file path from URL."""
        if self.database_url.startswith("sqlite:///"):
            return Path(self.database_url.replace("sqlite:///", ""))
        return Path("data/autoeval.db")

    def get_provider_key(self, provider: str) -> Optional[str]:
        """Get API key for a specific provider."""
        key_map = {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "google": self.google_api_key,
            "openrouter": self.openrouter_api_key,
        }
        return key_map.get(provider.lower())


# Global settings instance
settings = Settings()
