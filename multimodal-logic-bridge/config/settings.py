"""
Application Settings

Centralized configuration management using Pydantic Settings.
"""

from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    app_name: str = "Multimodal Logic Bridge"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")

    # API
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")

    # OpenAI
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4", env="OPENAI_MODEL")

    # Anthropic
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-3-opus-20240229", env="ANTHROPIC_MODEL")

    # Google Gemini
    google_api_key: Optional[str] = Field(default=None, env="GOOGLE_API_KEY")
    google_model: str = Field(default="gemini-1.5-pro", env="GOOGLE_MODEL")

    # OCR
    ocr_backend: str = Field(default="easyocr", env="OCR_BACKEND")
    ocr_languages: List[str] = Field(default=["en"], env="OCR_LANGUAGES")

    # Vision
    use_yolo: bool = Field(default=False, env="USE_YOLO")
    yolo_model_path: Optional[str] = Field(default=None, env="YOLO_MODEL_PATH")
    max_image_size: int = Field(default=2048, env="MAX_IMAGE_SIZE")
    enable_deskew: bool = Field(default=True, env="ENABLE_DESKEW")

    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_file: Optional[str] = Field(default=None, env="LOG_FILE")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
