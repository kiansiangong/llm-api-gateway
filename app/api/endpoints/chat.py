"""
Chat API endpoints for LLM API Gateway.

This module provides OpenAI-compatible chat completion endpoints
with caching, rate limiting, and usage tracking.
"""

import hashlib
import json
import logging
import time
import uuid
from typing import Dict, Any, Optional

import httpx
from fastapi import APIRouter, Request, Header, HTTPException, Response, Depends
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import extract_client_id
from app.services.cache import cache_service
from app.services.rate_limiter import TokenBucketRateLimiter
from app.db.database import get_db
from app.db.repository import store_token_usage

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize rate limiter
rate_limiter = TokenBucketRateLimiter(cache_service._client)


@router.post("/chat/completions")
async def chat_completions(
    request: Request, 
    authorization: str = Header(None),
    db: Session = Depends(get_db)
):
    """
    OpenAI-compatible chat completions endpoint.
    
    Provides transparent proxying to downstream LLM providers with
    caching, rate limiting, and usage tracking.
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        # Validate authorization header
        if not authorization or not authorization.startswith("Bearer "):
            logger.warning(f"Invalid authorization header for request {request_id}")
            raise HTTPException(
                status_code=401, 
                detail="Invalid or missing Bearer token"
            )

        # Extract and validate client ID from JWT
        token = authorization.split(" ")[1]
        client_id = extract_client_id(token)
        
        if not client_id:
            logger.warning(f"Invalid JWT token for request {request_id}")
            raise HTTPException(
                status_code=401, 
                detail="Invalid token or client_id missing"
            )

        logger.info(f"Processing request {request_id} for client {client_id}")

        # Apply rate limiting
        if settings.RATE_LIMIT_ENABLED:
            if not rate_limiter.is_allowed(client_id):
                logger.warning(f"Rate limit exceeded for client {client_id}")
                raise HTTPException(
                    status_code=429, 
                    detail="Too Many Requests"
                )

        request_body = await request.json()
        is_streaming_request = str(request_body.get("stream", False)).lower() in ('true', '1')
        if is_streaming_request:
            request_body["stream_options"] = {"include_usage": True}
        model_name = request_body.get("model")
        llm_api_url = settings.LLM_MODELS.get(model_name)

        if not llm_api_url:
            # Default to the first model if the model name is not specified or does not match
            llm_api_url = list(settings.LLM_MODELS.values())[0]

        headers = {"Authorization": authorization, "Content-Type": "application/json"}

        cache_key = None
        if settings.CACHE_ENABLED:
            request_body_str = json.dumps(request_body, sort_keys=True)
            request_hash = hashlib.sha256(request_body_str.encode("utf-8")).hexdigest()
            cache_key = f"llm_cache:{client_id}:{request_hash}"
            cached_response = cache_service.get(cache_key)
            if cached_response:
                usage = {}
                response_to_return = None
                try:
                    # Try to load as JSON, for new format and old non-streaming format
                    cached_data = json.loads(cached_response)
                    if isinstance(cached_data, dict) and "response" in cached_data:
                        # New format: {"response": ..., "usage": ...}
                        usage = cached_data.get("usage", {})
                        response_to_return = cached_data["response"]
                    else:
                        # Old format (non-streaming): The cached data is the response itself
                        response_to_return = cached_data
                except json.JSONDecodeError:
                    # Old format (streaming): The cached data is a raw string
                    response_to_return = cached_response

                if usage:
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)

                    # Offload the database operation to a thread pool
                    await run_in_threadpool(
                        store_token_usage,
                        db=db,
                        client_id=client_id,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        model=model_name,
                    )

                print("--- Returning CACHED response ---")
                if is_streaming_request:

                    async def stream_cached():
                        if isinstance(response_to_return, str):
                            yield response_to_return
                        else:
                            yield json.dumps(response_to_return)

                    return StreamingResponse(
                        stream_cached(), media_type="text/event-stream"
                    )
                else:
                    if not isinstance(response_to_return, str):
                        return Response(
                            content=json.dumps(response_to_return),
                            media_type="application/json",
                        )

        if is_streaming_request:
            print('streaming yes')
            async def stream_generator():
                full_response_content = b""
                start_time = time.time()
                try:
                    async with request.app.state.httpx_client.stream(
                        "POST",
                        llm_api_url,
                        headers=headers,
                        json=request_body,
                        timeout=60.0,
                    ) as response:
                        response.raise_for_status()
                        async for chunk in response.aiter_bytes():
                            full_response_content += chunk
                            yield chunk

                finally:
                    end_time = time.time()
                    streaming_duration = int((end_time - start_time) * 1000)  # in ms

                    usage = {}
                    try:
                        decoded_content = full_response_content.decode('utf-8')
                        lines = decoded_content.strip().split('\n')
                        for line in reversed(lines):
                            if line.startswith('data:'):
                                data_str = line[len('data:'):].strip()
                                if data_str != '[DONE]':
                                    data = json.loads(data_str)
                                    if 'usage' in data:
                                        usage = data['usage']
                                        break  # Found usage
                        print('usage in full response')
                        print(usage)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass  # Could not parse usage from the stream

                    if settings.CACHE_ENABLED and cache_key:
                        cached_data = {
                            "response": full_response_content.decode('utf-8'),
                            "usage": usage,
                        }
                        cache_service.set(
                            cache_key,
                            json.dumps(cached_data),
                            expire=3600,
                        )

                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", 0)
                        completion_tokens = usage.get("completion_tokens", 0)
                        await run_in_threadpool(
                            store_token_usage,
                            db=db,
                            client_id=client_id,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            model=model_name,
                        )
                        print('usage')
                        print(usage)

            return StreamingResponse(stream_generator(), media_type="text/event-stream")
        else:
            try:
                llm_response = await request.app.state.httpx_client.post(
                    llm_api_url,
                    headers=headers,
                    json=request_body,
                    timeout=60.0,
                )
                llm_response.raise_for_status()
                response_json = llm_response.json()

                if settings.CACHE_ENABLED and cache_key:
                    usage = response_json.get("usage", {})
                    cached_data = {"response": response_json, "usage": usage}
                    cache_service.set(cache_key, json.dumps(cached_data), expire=3600)

                response_json = llm_response.json()
                usage = response_json.get("usage", {})
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)

                await run_in_threadpool(
                    store_token_usage,
                    db=db,
                    client_id=client_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=model_name,
                )

                return Response(
                    content=llm_response.content,
                    media_type=llm_response.headers.get("content-type"),
                )

            except httpx.TimeoutException:
                raise HTTPException(
                    status_code=504, detail="Request to upstream LLM service timed out"
                )

            except httpx.RequestError as e:
                raise HTTPException(status_code=502, detail=f"Bad Gateway: {e}")

            except httpx.HTTPStatusError as e:
                raise HTTPException(
                    status_code=e.response.status_code, detail=e.response.text
                )

    except Exception as e:
        logger.error(f"Unexpected error in chat_completions: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring and load balancers.
    
    Returns:
        dict: Health status information
    """
    try:
        # Check Redis connection
        redis_healthy = cache_service.health_check()
        
        # Check rate limiter
        rate_limiter_healthy = rate_limiter.health_check()
        
        # Check database connection
        from app.db.database import test_connection
        db_healthy = test_connection()
        
        overall_healthy = redis_healthy and rate_limiter_healthy and db_healthy
        
        status = {
            "status": "healthy" if overall_healthy else "unhealthy",
            "timestamp": time.time(),
            "services": {
                "redis": "healthy" if redis_healthy else "unhealthy",
                "rate_limiter": "healthy" if rate_limiter_healthy else "unhealthy",
                "database": "healthy" if db_healthy else "unhealthy"
            }
        }
        
        if not overall_healthy:
            logger.warning(f"Health check failed: {status}")
        
        return status
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "status": "unhealthy",
            "timestamp": time.time(),
            "error": str(e)
        }


@router.get("/status")
async def get_status():
    """
    Get detailed system status and metrics.
    
    Returns:
        dict: System status and metrics
    """
    try:
        # Get cache info
        cache_info = cache_service.get_info()
        
        # Get rate limiter status
        rate_limiter_status = {
            "capacity": settings.RATE_LIMITER_CAPACITY,
            "refill_rate": settings.RATE_LIMITER_REFILL_RATE
        }
        
        return {
            "timestamp": time.time(),
            "cache": cache_info,
            "rate_limiter": rate_limiter_status,
            "features": {
                "cache_enabled": settings.CACHE_ENABLED,
                "rate_limit_enabled": settings.RATE_LIMIT_ENABLED,
                "monitoring_enabled": settings.MONITORING_ENABLED
            },
            "models": list(settings.LLM_MODELS.keys())
        }
        
    except Exception as e:
        logger.error(f"Status check error: {e}")
        return {
            "timestamp": time.time(),
            "error": str(e)
        }
