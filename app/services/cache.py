"""
Cache service module for LLM API Gateway.

This module provides Redis-based caching functionality for
response caching and rate limiting.
"""

import json
import logging
import pickle
from typing import Any, Optional, Union
from datetime import timedelta

import redis
from redis.exceptions import RedisError, ConnectionError, TimeoutError

from app.core.config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """
    Redis-based cache service for LLM API Gateway.
    
    Provides high-level caching operations with error handling
    and connection management.
    """
    
    def __init__(self):
        """Initialize Redis client with connection pooling."""
        self._client = None
        self._connect()
    
    def _connect(self):
        """Establish Redis connection with retry logic."""
        try:
            self._client = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                db=settings.REDIS_DB,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                retry_on_timeout=True,
                health_check_interval=30
            )
            
            # Test connection
            self._client.ping()
            logger.info("Redis connection established successfully")
            
        except (ConnectionError, TimeoutError) as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error connecting to Redis: {e}")
            raise
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found
        """
        try:
            value = self._client.get(key)
            if value is not None:
                logger.debug(f"Cache hit for key: {key}")
                return value
            else:
                logger.debug(f"Cache miss for key: {key}")
                return None
        except RedisError as e:
            logger.error(f"Redis error getting key {key}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error getting key {key}: {e}")
            return None
    
    def set(
        self, 
        key: str, 
        value: Any, 
        expire: Optional[Union[int, timedelta]] = None
    ) -> bool:
        """
        Set value in cache with optional expiration.
        
        Args:
            key: Cache key
            value: Value to cache
            expire: Expiration time in seconds or timedelta
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Serialize value if it's not a string
            if not isinstance(value, str):
                if isinstance(value, (dict, list)):
                    serialized_value = json.dumps(value)
                else:
                    serialized_value = pickle.dumps(value)
            else:
                serialized_value = value
            
            result = self._client.set(key, serialized_value, ex=expire)
            if result:
                logger.debug(f"Cached value for key: {key}")
                return True
            else:
                logger.warning(f"Failed to cache value for key: {key}")
                return False
                
        except RedisError as e:
            logger.error(f"Redis error setting key {key}: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error setting key {key}: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """
        Delete key from cache.
        
        Args:
            key: Cache key to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            result = self._client.delete(key)
            if result:
                logger.debug(f"Deleted cache key: {key}")
                return True
            else:
                logger.debug(f"Cache key not found: {key}")
                return False
        except RedisError as e:
            logger.error(f"Redis error deleting key {key}: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error deleting key {key}: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """
        Check if key exists in cache.
        
        Args:
            key: Cache key to check
            
        Returns:
            True if key exists, False otherwise
        """
        try:
            return bool(self._client.exists(key))
        except RedisError as e:
            logger.error(f"Redis error checking key {key}: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error checking key {key}: {e}")
            return False
    
    def get_ttl(self, key: str) -> int:
        """
        Get time to live for a key.
        
        Args:
            key: Cache key
            
        Returns:
            TTL in seconds, -1 if key doesn't exist, -2 if key has no expiration
        """
        try:
            return self._client.ttl(key)
        except RedisError as e:
            logger.error(f"Redis error getting TTL for key {key}: {e}")
            return -1
        except Exception as e:
            logger.error(f"Unexpected error getting TTL for key {key}: {e}")
            return -1
    
    def flush_all(self) -> bool:
        """
        Flush all keys from the current database.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self._client.flushdb()
            logger.info("Flushed all cache keys")
            return True
        except RedisError as e:
            logger.error(f"Redis error flushing database: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error flushing database: {e}")
            return False
    
    def get_info(self) -> dict:
        """
        Get Redis server information.
        
        Returns:
            Dictionary containing Redis server info
        """
        try:
            info = self._client.info()
            return {
                'redis_version': info.get('redis_version'),
                'connected_clients': info.get('connected_clients'),
                'used_memory_human': info.get('used_memory_human'),
                'keyspace': info.get('keyspace', {}),
                'uptime_in_seconds': info.get('uptime_in_seconds')
            }
        except RedisError as e:
            logger.error(f"Redis error getting info: {e}")
            return {}
        except Exception as e:
            logger.error(f"Unexpected error getting Redis info: {e}")
            return {}
    
    def health_check(self) -> bool:
        """
        Check Redis connection health.
        
        Returns:
            True if healthy, False otherwise
        """
        try:
            self._client.ping()
            return True
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
            return False
    
    def close(self):
        """Close Redis connection."""
        if self._client:
            try:
                self._client.close()
                logger.info("Redis connection closed")
            except Exception as e:
                logger.error(f"Error closing Redis connection: {e}")


# Create global cache service instance
cache_service = CacheService()

# Backward compatibility
redis_client = cache_service._client
