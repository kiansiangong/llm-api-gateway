"""
Rate limiting service module for LLM API Gateway.

This module provides token bucket rate limiting functionality
using Redis for distributed rate limiting across multiple instances.
"""

import logging
import time
from typing import Dict, Any, Optional

from redis import Redis
from redis.exceptions import RedisError

from app.core.config import settings

logger = logging.getLogger(__name__)


class RateLimitExceededError(Exception):
    """Exception raised when rate limit is exceeded."""
    pass


class TokenBucketRateLimiter:
    """
    A distributed token bucket rate limiter implemented with Redis and Lua scripts.

    This class provides atomic rate limiting based on a token bucket algorithm,
    where each client has a bucket that refills with tokens over time.
    Each request consumes one token. The implementation uses Lua scripts
    for atomic operations across Redis.
    """

    def __init__(self, redis_client: Redis):
        """
        Initialize the rate limiter.

        Args:
            redis_client: An active redis-py client instance
        """
        self.redis = redis_client
        self.capacity = settings.RATE_LIMITER_CAPACITY
        self.refill_rate = settings.RATE_LIMITER_REFILL_RATE
        
        # Validate configuration
        if self.capacity <= 0:
            raise ValueError("Rate limiter capacity must be positive")
        if self.refill_rate <= 0:
            raise ValueError("Rate limiter refill rate must be positive")
        
        # Register Lua script for atomic token bucket operations
        self.lua_script = self.redis.register_script(self._get_lua_script())
        
        logger.info(f"Rate limiter initialized: capacity={self.capacity}, refill_rate={self.refill_rate}")

    def _get_lua_script(self) -> str:
        """
        Get the Lua script for atomic token bucket operations.
        
        Returns:
            str: Lua script for token bucket logic
        """
        return """
            local capacity = tonumber(ARGV[1])
            local refill_rate = tonumber(ARGV[2])
            local current_time = tonumber(ARGV[3])
            local requested = tonumber(ARGV[4])

            local bucket = redis.call('hmget', KEYS[1], 'tokens', 'last_refill')
            local current_tokens = tonumber(bucket[1])
            local last_refill = tonumber(bucket[2])

            if current_tokens == nil then
              current_tokens = capacity
              last_refill = current_time
            end

            local elapsed = current_time - last_refill
            if elapsed > 0 then
              local new_tokens = elapsed * refill_rate
              current_tokens = math.min(capacity, current_tokens + new_tokens)
              last_refill = current_time
            end

            if current_tokens >= requested then
              current_tokens = current_tokens - requested
              redis.call('hmset', KEYS[1], 'tokens', current_tokens, 'last_refill', last_refill)
              redis.call('expire', KEYS[1], 3600)  -- Expire bucket after 1 hour of inactivity
              return 1
            else
              return 0
            end
        """

    def is_allowed(self, client_id: str, tokens_requested: int = 1) -> bool:
        """
        Check if a request from a given client is allowed under the rate limit.

        Args:
            client_id: The unique identifier for the client
            tokens_requested: Number of tokens to consume (default: 1)

        Returns:
            bool: True if the request is allowed, False otherwise
        """
        if not client_id:
            logger.warning("Empty client_id provided to rate limiter")
            return False
        
        if tokens_requested <= 0:
            logger.warning(f"Invalid tokens_requested: {tokens_requested}")
            return False
        
        try:
            key = f"rate_limit:{client_id}"
            current_time = time.time()

            # Execute the Lua script atomically
            is_allowed = self.lua_script(
                keys=[key], 
                args=[self.capacity, self.refill_rate, current_time, tokens_requested]
            )

            result = bool(is_allowed)
            
            if result:
                logger.debug(f"Rate limit check passed for client {client_id}")
            else:
                logger.warning(f"Rate limit exceeded for client {client_id}")
            
            return result
            
        except RedisError as e:
            logger.error(f"Redis error in rate limiter for client {client_id}: {e}")
            # Fail open - allow request if Redis is unavailable
            return True
        except Exception as e:
            logger.error(f"Unexpected error in rate limiter for client {client_id}: {e}")
            # Fail open - allow request on unexpected errors
            return True

    def get_remaining_tokens(self, client_id: str) -> Optional[int]:
        """
        Get the number of remaining tokens for a client.

        Args:
            client_id: The unique identifier for the client

        Returns:
            int: Number of remaining tokens, or None if error
        """
        if not client_id:
            return None
        
        try:
            key = f"rate_limit:{client_id}"
            bucket = self.redis.hmget(key, 'tokens', 'last_refill')
            
            if not bucket[0] or not bucket[1]:
                return self.capacity
            
            current_tokens = float(bucket[0])
            last_refill = float(bucket[1])
            current_time = time.time()
            
            # Calculate refilled tokens
            elapsed = current_time - last_refill
            if elapsed > 0:
                new_tokens = elapsed * self.refill_rate
                current_tokens = min(self.capacity, current_tokens + new_tokens)
            
            return int(current_tokens)
            
        except (RedisError, ValueError, TypeError) as e:
            logger.error(f"Error getting remaining tokens for client {client_id}: {e}")
            return None

    def get_reset_time(self, client_id: str) -> Optional[float]:
        """
        Get the time when the bucket will be full again.

        Args:
            client_id: The unique identifier for the client

        Returns:
            float: Timestamp when bucket will be full, or None if error
        """
        if not client_id:
            return None
        
        try:
            remaining = self.get_remaining_tokens(client_id)
            if remaining is None:
                return None
            
            if remaining >= self.capacity:
                return time.time()
            
            tokens_needed = self.capacity - remaining
            time_needed = tokens_needed / self.refill_rate
            
            return time.time() + time_needed
            
        except Exception as e:
            logger.error(f"Error calculating reset time for client {client_id}: {e}")
            return None

    def get_status(self, client_id: str) -> Dict[str, Any]:
        """
        Get comprehensive rate limit status for a client.

        Args:
            client_id: The unique identifier for the client

        Returns:
            dict: Rate limit status information
        """
        try:
            remaining = self.get_remaining_tokens(client_id)
            reset_time = self.get_reset_time(client_id)
            
            return {
                'client_id': client_id,
                'capacity': self.capacity,
                'refill_rate': self.refill_rate,
                'remaining_tokens': remaining,
                'reset_time': reset_time,
                'is_limited': remaining is not None and remaining <= 0
            }
        except Exception as e:
            logger.error(f"Error getting status for client {client_id}: {e}")
            return {
                'client_id': client_id,
                'error': str(e)
            }

    def reset_client(self, client_id: str) -> bool:
        """
        Reset rate limit for a specific client.

        Args:
            client_id: The unique identifier for the client

        Returns:
            bool: True if successful, False otherwise
        """
        if not client_id:
            return False
        
        try:
            key = f"rate_limit:{client_id}"
            result = self.redis.delete(key)
            logger.info(f"Reset rate limit for client {client_id}")
            return bool(result)
        except RedisError as e:
            logger.error(f"Error resetting rate limit for client {client_id}: {e}")
            return False

    def health_check(self) -> bool:
        """
        Check if the rate limiter is healthy.

        Returns:
            bool: True if healthy, False otherwise
        """
        try:
            # Test with a dummy client ID
            test_client = "health_check_test"
            self.is_allowed(test_client)
            return True
        except Exception as e:
            logger.error(f"Rate limiter health check failed: {e}")
            return False
