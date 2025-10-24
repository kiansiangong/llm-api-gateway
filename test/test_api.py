"""
Comprehensive API tests for LLM API Gateway.

This module provides pytest-based tests for the API gateway,
including unit tests, integration tests, and performance tests.
"""

import json
import os
import time
from typing import Dict, Any
from unittest.mock import patch, MagicMock

import pytest
import requests
from fastapi.testclient import TestClient

# Import the application
from app.main import app

# Test configuration
TEST_BASE_URL = os.getenv("TEST_API_URL", "http://localhost:8000")
TEST_CLIENT_ID = "test_client_123"
TEST_JWT_SECRET = "test_secret_key"

# Sample JWT payload for testing
TEST_JWT_PAYLOAD = {
    "client_id": TEST_CLIENT_ID,
    "tenant_id": "test_tenant",
    "exp": int(time.time()) + 3600
}

# Test request payloads
SIMPLE_CHAT_PAYLOAD = {
    "model": "test-model",
    "messages": [
        {
            "role": "user",
            "content": "Write a short, 3-sentence story about a robot who discovers music."
        }
    ],
    "temperature": 0.1,
    "max_tokens": 100
}

TOOL_CALLING_PAYLOAD = {
    "model": "test-model",
    "messages": [
        {
            "content": "You are an AI assistant that follows instruction extremely well. Help as much as you can.",
            "role": "system",
        },
        {
            "content": "How is the weather in San Francisco? Always use get_weather tools.",
            "role": "user",
        },
    ],
    "tool_choice": "auto",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City and state, e.g., San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location", "unit"],
                },
            },
        }
    ],
}

STREAMING_PAYLOAD = {
    "model": "test-model",
    "messages": [
        {
            "role": "user",
            "content": "Tell me a joke."
        }
    ],
    "stream": True,
    "temperature": 0.7
}


# Test fixtures
@pytest.fixture
def test_client():
    """Create a test client for the FastAPI application."""
    return TestClient(app)


@pytest.fixture
def mock_jwt_token():
    """Create a mock JWT token for testing."""
    import jwt
    return jwt.encode(TEST_JWT_PAYLOAD, TEST_JWT_SECRET, algorithm="HS256")


@pytest.fixture
def auth_headers(mock_jwt_token):
    """Create authentication headers for testing."""
    return {
        "Authorization": f"Bearer {mock_jwt_token}",
        "Content-Type": "application/json"
    }


# Unit Tests
class TestHealthEndpoints:
    """Test health and status endpoints."""
    
    def test_health_check(self, test_client):
        """Test the health check endpoint."""
        response = test_client.get("/v1/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "timestamp" in data
        assert "services" in data
    
    def test_status_endpoint(self, test_client):
        """Test the status endpoint."""
        response = test_client.get("/v1/status")
        assert response.status_code == 200
        
        data = response.json()
        assert "timestamp" in data
        assert "cache" in data
        assert "rate_limiter" in data
        assert "features" in data


class TestAuthentication:
    """Test authentication and authorization."""
    
    def test_missing_authorization_header(self, test_client):
        """Test request without authorization header."""
        response = test_client.post("/v1/chat/completions", json=SIMPLE_CHAT_PAYLOAD)
        assert response.status_code == 401
        assert "Invalid or missing Bearer token" in response.json()["detail"]
    
    def test_invalid_authorization_format(self, test_client):
        """Test request with invalid authorization format."""
        headers = {"Authorization": "Invalid token"}
        response = test_client.post(
            "/v1/chat/completions", 
            headers=headers, 
            json=SIMPLE_CHAT_PAYLOAD
        )
        assert response.status_code == 401
    
    def test_valid_authorization(self, test_client, auth_headers):
        """Test request with valid authorization."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_response = MagicMock()
                mock_response.json.return_value = {"choices": [{"message": {"content": "Test response"}}]}
                mock_response.status_code = 200
                mock_post.return_value = mock_response
                
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                # Should not return 401 for valid auth
                assert response.status_code != 401


class TestRateLimiting:
    """Test rate limiting functionality."""
    
    def test_rate_limit_exceeded(self, test_client, auth_headers):
        """Test rate limit exceeded scenario."""
        with patch('app.api.endpoints.chat.rate_limiter.is_allowed', return_value=False):
            response = test_client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json=SIMPLE_CHAT_PAYLOAD
            )
            assert response.status_code == 429
            assert "Too Many Requests" in response.json()["detail"]


class TestCaching:
    """Test caching functionality."""
    
    def test_cache_miss_and_hit(self, test_client, auth_headers):
        """Test cache miss followed by cache hit."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                # Mock the downstream response
                mock_response = MagicMock()
                mock_response.json.return_value = {
                    "choices": [{"message": {"content": "Test response"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                }
                mock_response.status_code = 200
                mock_post.return_value = mock_response
                
                # First request (cache miss)
                response1 = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                assert response1.status_code == 200
                
                # Second request (should be cache hit)
                response2 = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                assert response2.status_code == 200


class TestChatCompletions:
    """Test chat completions endpoint."""
    
    def test_simple_chat_completion(self, test_client, auth_headers):
        """Test simple chat completion request."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_response = MagicMock()
                mock_response.json.return_value = {
                    "choices": [{"message": {"content": "Test response"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                }
                mock_response.status_code = 200
                mock_post.return_value = mock_response
                
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                assert response.status_code == 200
    
    def test_tool_calling_request(self, test_client, auth_headers):
        """Test tool calling request."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_response = MagicMock()
                mock_response.json.return_value = {
                    "choices": [{"message": {"content": "Tool response"}}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 8}
                }
                mock_response.status_code = 200
                mock_post.return_value = mock_response
                
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=TOOL_CALLING_PAYLOAD
                )
                assert response.status_code == 200
    
    def test_streaming_request(self, test_client, auth_headers):
        """Test streaming request."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.stream') as mock_stream:
                # Mock streaming response
                mock_response = MagicMock()
                mock_response.aiter_bytes.return_value = [
                    b'data: {"choices": [{"delta": {"content": "Test"}}]}\n\n',
                    b'data: [DONE]\n\n'
                ]
                mock_response.raise_for_status.return_value = None
                mock_stream.return_value.__aenter__.return_value = mock_response
                
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=STREAMING_PAYLOAD
                )
                assert response.status_code == 200


class TestErrorHandling:
    """Test error handling scenarios."""
    
    def test_downstream_service_error(self, test_client, auth_headers):
        """Test downstream service error handling."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_post.side_effect = requests.exceptions.RequestException("Connection error")
                
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                assert response.status_code == 502
    
    def test_invalid_model_request(self, test_client, auth_headers):
        """Test request with invalid model."""
        invalid_payload = SIMPLE_CHAT_PAYLOAD.copy()
        invalid_payload["model"] = "invalid-model"
        
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_response = MagicMock()
                mock_response.json.return_value = {"error": "Model not found"}
                mock_response.status_code = 404
                mock_post.return_value = mock_response
                
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=invalid_payload
                )
                # Should still work as it falls back to first available model
                assert response.status_code == 200


# Performance Tests
class TestPerformance:
    """Test performance characteristics."""
    
    def test_response_time(self, test_client, auth_headers):
        """Test response time is within acceptable limits."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_response = MagicMock()
                mock_response.json.return_value = {
                    "choices": [{"message": {"content": "Test response"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                }
                mock_response.status_code = 200
                mock_post.return_value = mock_response
                
                start_time = time.time()
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                end_time = time.time()
                
                assert response.status_code == 200
                assert (end_time - start_time) < 5.0  # Should respond within 5 seconds


# Integration Tests
class TestIntegration:
    """Test integration scenarios."""
    
    def test_full_workflow(self, test_client, auth_headers):
        """Test complete workflow from request to response."""
        with patch('app.api.endpoints.chat.settings.LLM_MODELS', {'test-model': 'http://test-url'}):
            with patch('app.api.endpoints.chat.httpx.AsyncClient.post') as mock_post:
                mock_response = MagicMock()
                mock_response.json.return_value = {
                    "choices": [{"message": {"content": "Integration test response"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10}
                }
                mock_response.status_code = 200
                mock_post.return_value = mock_response
                
                # Test the complete flow
                response = test_client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json=SIMPLE_CHAT_PAYLOAD
                )
                
                assert response.status_code == 200
                data = response.json()
                assert "choices" in data
                assert len(data["choices"]) > 0


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
