"""
Comprehensive cache service tests for LLM API Gateway.

This module provides pytest-based tests for the cache service,
including Redis connection tests, cache operations, and performance tests.
"""

import os
import time
from unittest.mock import patch, MagicMock

import pytest
import redis
from redis.exceptions import ConnectionError, TimeoutError

# Import the cache service
from app.services.cache import CacheService


# Test configuration
TEST_REDIS_HOST = os.getenv("TEST_REDIS_HOST", "localhost")
TEST_REDIS_PORT = int(os.getenv("TEST_REDIS_PORT", "6379"))
TEST_REDIS_DB = int(os.getenv("TEST_REDIS_DB", "0"))


# Test fixtures
@pytest.fixture
def cache_service():
    """Create a cache service instance for testing."""
    return CacheService(
        host=TEST_REDIS_HOST,
        port=TEST_REDIS_PORT,
        db=TEST_REDIS_DB
    )


@pytest.fixture
def mock_redis():
    """Create a mock Redis client for testing."""
    mock_redis = MagicMock()
    mock_redis.ping.return_value = True
    mock_redis.set.return_value = True
    mock_redis.get.return_value = None
    mock_redis.delete.return_value = 1
    mock_redis.exists.return_value = False
    mock_redis.ttl.return_value = -1
    mock_redis.flushdb.return_value = True
    mock_redis.info.return_value = {"redis_version": "6.2.0"}
    return mock_redis


# Unit Tests
class TestCacheService:
    """Test the CacheService class."""
    
    def test_cache_service_initialization(self, cache_service):
        """Test cache service initialization."""
        assert cache_service.host == TEST_REDIS_HOST
        assert cache_service.port == TEST_REDIS_PORT
        assert cache_service.db == TEST_REDIS_DB
        assert cache_service.redis_client is None  # Not connected yet
    
    def test_connect_success(self, cache_service, mock_redis):
        """Test successful Redis connection."""
        with patch('redis.Redis', return_value=mock_redis):
            result = cache_service.connect()
            assert result is True
            assert cache_service.redis_client is not None
    
    def test_connect_failure(self, cache_service):
        """Test Redis connection failure."""
        with patch('redis.Redis', side_effect=ConnectionError("Connection failed")):
            result = cache_service.connect()
            assert result is False
            assert cache_service.redis_client is None
    
    def test_health_check_success(self, cache_service, mock_redis):
        """Test successful health check."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            result = cache_service.health_check()
            assert result["status"] == "healthy"
            assert "timestamp" in result
            assert "redis_version" in result
    
    def test_health_check_failure(self, cache_service):
        """Test health check failure."""
        result = cache_service.health_check()
        assert result["status"] == "unhealthy"
        assert "error" in result


class TestCacheOperations:
    """Test cache operations."""
    
    def test_set_and_get(self, cache_service, mock_redis):
        """Test set and get operations."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            # Test set operation
            result = cache_service.set("test_key", "test_value", ttl=300)
            assert result is True
            mock_redis.set.assert_called_once_with("test_key", "test_value", ex=300)
            
            # Test get operation
            mock_redis.get.return_value = "test_value"
            value = cache_service.get("test_key")
            assert value == "test_value"
            mock_redis.get.assert_called_once_with("test_key")
    
    def test_get_nonexistent_key(self, cache_service, mock_redis):
        """Test getting a nonexistent key."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            mock_redis.get.return_value = None
            
            value = cache_service.get("nonexistent_key")
            assert value is None
    
    def test_delete_key(self, cache_service, mock_redis):
        """Test key deletion."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            result = cache_service.delete("test_key")
            assert result is True
            mock_redis.delete.assert_called_once_with("test_key")
    
    def test_key_exists(self, cache_service, mock_redis):
        """Test key existence check."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            # Test existing key
            mock_redis.exists.return_value = True
            exists = cache_service.exists("test_key")
            assert exists is True
            
            # Test nonexistent key
            mock_redis.exists.return_value = False
            exists = cache_service.exists("nonexistent_key")
            assert exists is False
    
    def test_get_ttl(self, cache_service, mock_redis):
        """Test TTL retrieval."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            mock_redis.ttl.return_value = 300
            
            ttl = cache_service.get_ttl("test_key")
            assert ttl == 300
            mock_redis.ttl.assert_called_once_with("test_key")
    
    def test_flush_all(self, cache_service, mock_redis):
        """Test flushing all keys."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            result = cache_service.flush_all()
            assert result is True
            mock_redis.flushdb.assert_called_once()


class TestCacheErrorHandling:
    """Test cache error handling."""
    
    def test_operation_without_connection(self, cache_service):
        """Test operations without connection."""
        # Test get without connection
        value = cache_service.get("test_key")
        assert value is None
        
        # Test set without connection
        result = cache_service.set("test_key", "test_value")
        assert result is False
        
        # Test delete without connection
        result = cache_service.delete("test_key")
        assert result is False
    
    def test_redis_timeout_error(self, cache_service):
        """Test Redis timeout error handling."""
        mock_redis = MagicMock()
        mock_redis.ping.side_effect = TimeoutError("Connection timeout")
        
        with patch('redis.Redis', return_value=mock_redis):
            result = cache_service.connect()
            assert result is False
    
    def test_operation_errors(self, cache_service, mock_redis):
        """Test operation error handling."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            # Test set error
            mock_redis.set.side_effect = Exception("Redis error")
            result = cache_service.set("test_key", "test_value")
            assert result is False
            
            # Test get error
            mock_redis.get.side_effect = Exception("Redis error")
            value = cache_service.get("test_key")
            assert value is None


class TestCachePerformance:
    """Test cache performance characteristics."""
    
    def test_batch_operations(self, cache_service, mock_redis):
        """Test batch operations performance."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            # Test multiple set operations
            start_time = time.time()
            for i in range(100):
                cache_service.set(f"key_{i}", f"value_{i}")
            end_time = time.time()
            
            # Should complete within reasonable time
            assert (end_time - start_time) < 1.0
    
    def test_connection_retry(self, cache_service):
        """Test connection retry mechanism."""
        call_count = 0
        
        def mock_redis_factory(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Connection failed")
            return MagicMock()
        
        with patch('redis.Redis', side_effect=mock_redis_factory):
            result = cache_service.connect()
            assert result is True
            assert call_count == 3  # Should retry 3 times


class TestCacheIntegration:
    """Test cache integration scenarios."""
    
    def test_cache_lifecycle(self, cache_service, mock_redis):
        """Test complete cache lifecycle."""
        with patch('redis.Redis', return_value=mock_redis):
            # Connect
            assert cache_service.connect() is True
            
            # Set a key
            assert cache_service.set("lifecycle_key", "lifecycle_value", ttl=60) is True
            
            # Check if key exists
            mock_redis.exists.return_value = True
            assert cache_service.exists("lifecycle_key") is True
            
            # Get the key
            mock_redis.get.return_value = "lifecycle_value"
            assert cache_service.get("lifecycle_key") == "lifecycle_value"
            
            # Get TTL
            mock_redis.ttl.return_value = 60
            assert cache_service.get_ttl("lifecycle_key") == 60
            
            # Delete the key
            assert cache_service.delete("lifecycle_key") is True
            
            # Close connection
            cache_service.close()
            assert cache_service.redis_client is None
    
    def test_cache_with_ttl(self, cache_service, mock_redis):
        """Test cache operations with TTL."""
        with patch('redis.Redis', return_value=mock_redis):
            cache_service.connect()
            
            # Set with TTL
            assert cache_service.set("ttl_key", "ttl_value", ttl=300) is True
            mock_redis.set.assert_called_with("ttl_key", "ttl_value", ex=300)
            
            # Check TTL
            mock_redis.ttl.return_value = 300
            assert cache_service.get_ttl("ttl_key") == 300


# Manual test function for Redis connection
def test_redis_connection_manual():
    """
    Manual test for Redis connection.
    This function can be run independently to test actual Redis connectivity.
    """
    print("--- Testing Redis Connection ---")
    
    try:
        # Create a Redis client
        r = redis.Redis(
            host=TEST_REDIS_HOST,
            port=TEST_REDIS_PORT,
            db=TEST_REDIS_DB,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5
        )

        # Ping the Redis server to check the connection
        r.ping()
        print("✅ Redis connection successful!")

        # Perform a simple SET and GET operation
        print("\n--- Performing SET/GET test ---")
        r.set("test_key", "test_value", ex=60)
        value = r.get("test_key")
        print(f"SET 'test_key' to 'test_value'")
        print(f"GET 'test_key': {value}")

        if value == "test_value":
            print("✅ SET/GET test successful!")
        else:
            print("❌ SET/GET test failed.")

        # Test TTL
        ttl = r.ttl("test_key")
        print(f"TTL for 'test_key': {ttl} seconds")

        # Clean up the test key
        r.delete("test_key")
        print("✅ Cleaned up test key.")

        # Test cache service
        print("\n--- Testing CacheService ---")
        cache_service = CacheService(
            host=TEST_REDIS_HOST,
            port=TEST_REDIS_PORT,
            db=TEST_REDIS_DB
        )
        
        if cache_service.connect():
            print("✅ CacheService connection successful!")
            
            # Test cache operations
            cache_service.set("cache_test", "cache_value", ttl=60)
            cached_value = cache_service.get("cache_test")
            print(f"Cache test: {cached_value}")
            
            cache_service.delete("cache_test")
            cache_service.close()
            print("✅ CacheService test completed!")
        else:
            print("❌ CacheService connection failed!")

    except ConnectionError as e:
        print(f"❌ Redis connection failed: {e}")
        print("Please make sure Redis is running and accessible.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")


if __name__ == "__main__":
    # Run manual Redis connection test
    test_redis_connection_manual()
    
    # Run pytest tests
    pytest.main([__file__, "-v"])
