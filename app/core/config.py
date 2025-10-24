"""
Configuration module for LLM API Gateway.

This module handles all application settings, environment variables,
and configuration validation using Pydantic.
"""

import os
import logging
from typing import Dict, Any, Optional

from pydantic import Field, validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


def get_llm_models_from_env() -> Dict[str, str]:
    """
    Parse LLM model configurations from environment variables.
    
    Models are configured using MODEL_{index}_NAME and MODEL_{index}_URL
    environment variables, where index starts from 1.
    
    Returns:
        Dict[str, str]: Dictionary mapping model names to their API endpoints
    """
    models = {}
    index = 1
    
    while True:
        model_name = os.environ.get(f"MODEL_{index}_NAME")
        model_url = os.environ.get(f"MODEL_{index}_URL")
        
        if model_name and model_url:
            models[model_name] = model_url
            logger.info(f"Configured model: {model_name} -> {model_url}")
            index += 1
        else:
            break
    
    if not models:
        logger.warning("No LLM models configured. Please set MODEL_1_NAME and MODEL_1_URL environment variables.")
    
    return models


class Settings(BaseSettings):
    """
    Application settings and configuration.
    
    All settings are loaded from environment variables with fallback defaults.
    Uses Pydantic for validation and type checking.
    """
    
    # Feature Flags
    CACHE_ENABLED: bool = Field(
        default=True,
        description="Enable Redis-based response caching"
    )
    RATE_LIMIT_ENABLED: bool = Field(
        default=True,
        description="Enable per-client rate limiting"
    )
    MONITORING_ENABLED: bool = Field(
        default=True,
        description="Enable comprehensive logging and monitoring"
    )

    # Database Configuration
    SQL_USERNAME: str = Field(
        ...,
        description="PostgreSQL username"
    )
    SQL_PASSWORD: str = Field(
        ...,
        description="PostgreSQL password"
    )
    SQL_DB: str = Field(
        ...,
        description="PostgreSQL database name"
    )
    DB_HOST: str = Field(
        default="localhost",
        description="PostgreSQL host"
    )
    DB_PORT: str = Field(
        default="5432",
        description="PostgreSQL port"
    )

    # Redis Configuration
    REDIS_HOST: str = Field(
        default="localhost",
        description="Redis host"
    )
    REDIS_PORT: int = Field(
        default=6379,
        description="Redis port"
    )
    REDIS_DB: int = Field(
        default=0,
        description="Redis database number"
    )

    # Rate Limiter Configuration
    RATE_LIMITER_CAPACITY: int = Field(
        default=100,
        description="Token bucket capacity (requests per client)"
    )
    RATE_LIMITER_REFILL_RATE: int = Field(
        default=10,
        description="Token bucket refill rate (requests per second)"
    )

    # LLM API Models
    LLM_MODELS: Dict[str, str] = Field(
        default_factory=get_llm_models_from_env,
        description="Dictionary of available LLM models and their endpoints"
    )

    # JWT Configuration
    JWT_SECRET: Optional[str] = Field(
        default=None,
        description="JWT secret for token validation"
    )

    @validator('LLM_MODELS')
    def validate_llm_models(cls, v):
        """Validate that at least one LLM model is configured."""
        if not v:
            raise ValueError("At least one LLM model must be configured")
        return v

    @validator('RATE_LIMITER_CAPACITY')
    def validate_capacity(cls, v):
        """Validate rate limiter capacity is positive."""
        if v <= 0:
            raise ValueError("Rate limiter capacity must be positive")
        return v

    @validator('RATE_LIMITER_REFILL_RATE')
    def validate_refill_rate(cls, v):
        """Validate rate limiter refill rate is positive."""
        if v <= 0:
            raise ValueError("Rate limiter refill rate must be positive")
        return v

    @property
    def database_url(self) -> str:
        """Get the complete database connection URL."""
        return f"postgresql://{self.SQL_USERNAME}:{self.SQL_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.SQL_DB}"

    @property
    def redis_url(self) -> str:
        """Get the complete Redis connection URL."""
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True
    )


# Create a single, reusable instance of the settings
try:
    settings = Settings()
    logger.info("Configuration loaded successfully")
except Exception as e:
    logger.error(f"Failed to load configuration: {e}")
    raise