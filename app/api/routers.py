"""
API router configuration for LLM API Gateway.

This module configures the main API router and includes
all endpoint routers with appropriate prefixes and tags.
"""

from fastapi import APIRouter

from app.api.endpoints import chat

# API version prefix
API_PREFIX = '/v9'

# Create main API router
api_router = APIRouter()

# Include chat endpoints with tags for documentation
api_router.include_router(
    chat.router, 
    prefix=API_PREFIX,
    tags=["Chat Completions"],
    responses={
        401: {"description": "Unauthorized - Invalid or missing Bearer token"},
        429: {"description": "Too Many Requests - Rate limit exceeded"},
        502: {"description": "Bad Gateway - Downstream service error"},
        504: {"description": "Gateway Timeout - Request timeout"}
    }
)
