"""
LLM API Gateway - Main Application Module

A high-performance API gateway optimized for Nvidia Run:AI self-hosted models,
providing transparent monitoring and management for LLMaaS workloads.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app.api.routers import api_router
from app.core.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager for startup and shutdown events.
    
    Manages the lifecycle of HTTP client connections and other resources.
    """
    logger.info("Starting LLM API Gateway...")
    
    # Initialize HTTP client for downstream LLM requests
    app.state.httpx_client = httpx.AsyncClient(
        timeout=httpx.Timeout(60.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=100)
    )
    
    logger.info("LLM API Gateway started successfully")
    
    try:
        yield
    finally:
        logger.info("Shutting down LLM API Gateway...")
        await app.state.httpx_client.aclose()
        logger.info("LLM API Gateway shutdown complete")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Returns:
        FastAPI: Configured FastAPI application instance
    """
    app = FastAPI(
        title="LLM API Gateway",
        description="A high-performance API gateway optimized for Nvidia Run:AI self-hosted models",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Add trusted host middleware for security
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"]  # Configure appropriately for production
    )
    
    # Include API routes
    app.include_router(api_router)
    
    return app


# Create the application instance
app = create_app()
