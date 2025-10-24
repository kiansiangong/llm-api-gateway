"""
Comprehensive load testing suite for LLM API Gateway.

This module provides Locust-based load testing for the API gateway,
including various test scenarios, user behaviors, and performance metrics.
"""

import json
import os
import random
import time
from typing import Dict, List, Any

from faker import Faker
from locust import HttpUser, task, between, events
from locust.exception import StopUser

# Load configuration from environment variables
TEST_HOST = os.getenv("LOCUST_HOST", "http://127.0.0.1:8000")
CLIENT_ID = os.getenv("LOCUST_CLIENT_ID", "test_client")
CLIENT_SECRET = os.getenv("LOCUST_CLIENT_SECRET", "test_secret")
TOKEN_URL = os.getenv("LOCUST_TOKEN_URL", "/v1/oauth/token")

# Test configuration
TEST_MODELS = [
    "qwen3-235b-instruct",
]

# Create a single Faker instance to be reused
fake = Faker()

# Sample prompts for different scenarios
SIMPLE_PROMPTS = [
    "What is the capital of France?",
    "Explain quantum computing in simple terms.",
    "Write a short poem about nature.",
    "What are the benefits of renewable energy?",
    "How does machine learning work?"
]

COMPLEX_PROMPTS = [
    "Write a comprehensive analysis of the impact of artificial intelligence on modern society, including economic, social, and ethical considerations.",
    "Create a detailed business plan for a sustainable technology startup, including market analysis, financial projections, and implementation strategy.",
    "Analyze the current state of climate change and propose innovative solutions for carbon reduction in the transportation sector.",
    "Design a complete curriculum for teaching computer science to high school students, including hands-on projects and assessment methods.",
    "Develop a comprehensive cybersecurity framework for small and medium-sized businesses, including threat assessment and mitigation strategies."
]

TOOL_CALLING_PROMPTS = [
    "What's the weather like in San Francisco? Use the get_weather function.",
    "Calculate the compound interest for $10,000 invested at 5% for 10 years using the calculator function.",
    "Find the latest news about artificial intelligence using the search_news function.",
    "Convert 100 USD to EUR using the currency_converter function.",
    "Get the current stock price of Apple Inc. using the stock_price function."
]


class BaseAPIUser(HttpUser):
    """
    Base class for API users with common functionality.
    """
    
    host = TEST_HOST
    wait_time = between(1, 3)  # Wait 1-3 seconds between requests
    
    def on_start(self):
        """
        Initialize the user session with authentication.
        """
        try:
            # Acquire JWT token
            payload = {
                "grantType": "client_credentials",
                "clientID": CLIENT_ID,
                "clientSecret": CLIENT_SECRET,
            }
            
            response = self.client.post(TOKEN_URL, json=payload, timeout=10)
            if response.status_code == 200:
                jwt_token = response.json()["accessToken"]
                self.headers = {
                    "Authorization": f"Bearer {jwt_token}",
                    "Content-Type": "application/json",
                }
                self.authenticated = True
            else:
                self.authenticated = False
                print(f"Authentication failed: {response.status_code}")
        except Exception as e:
            print(f"Authentication error: {e}")
            self.authenticated = False
    
    def on_stop(self):
        """
        Cleanup when user stops.
        """
        pass


class SimpleChatUser(BaseAPIUser):
    """
    User that performs simple chat completions.
    """
    
    @task(3)
    def simple_chat_completion(self):
        """
        Simple chat completion with basic prompts.
        """
        if not self.authenticated:
            return
            
        prompt = random.choice(SIMPLE_PROMPTS)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": random.uniform(0.1, 0.9),
            "max_tokens": random.randint(50, 200)
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="simple_chat",
            timeout=120,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")
    
    @task(1)
    def health_check(self):
        """
        Check API health status.
        """
        self.client.get("/v1/health", name="health_check", timeout=10)
    
    @task(1)
    def status_check(self):
        """
        Check API status.
        """
        self.client.get("/v1/status", name="status_check", timeout=10)


class ComplexChatUser(BaseAPIUser):
    """
    User that performs complex chat completions with longer prompts.
    """
    
    wait_time = between(5, 10)  # Longer wait time for complex requests
    
    @task(2)
    def complex_chat_completion(self):
        """
        Complex chat completion with detailed prompts.
        """
        if not self.authenticated:
            return
            
        prompt = random.choice(COMPLEX_PROMPTS)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": random.uniform(0.3, 0.8),
            "max_tokens": random.randint(500, 2000)
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="complex_chat",
            timeout=300,  # Longer timeout for complex requests
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")
    
    @task(1)
    def streaming_chat_completion(self):
        """
        Streaming chat completion.
        """
        if not self.authenticated:
            return
            
        prompt = fake.sentence(nb_words=20)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "temperature": random.uniform(0.1, 0.7)
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="streaming_chat",
            timeout=120,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")


class ToolCallingUser(BaseAPIUser):
    """
    User that performs tool calling requests.
    """
    
    @task(2)
    def tool_calling_completion(self):
        """
        Tool calling completion.
        """
        if not self.authenticated:
            return
            
        prompt = random.choice(TOOL_CALLING_PROMPTS)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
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
                                    "description": "City and state, e.g., San Francisco, CA"
                                }
                            },
                            "required": ["location"]
                        }
                    }
                }
            ],
            "tool_choice": "auto",
            "temperature": random.uniform(0.1, 0.5)
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="tool_calling",
            timeout=120,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")
    
    @task(1)
    def multi_turn_conversation(self):
        """
        Multi-turn conversation.
        """
        if not self.authenticated:
            return
            
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you! How can I help you today?"},
            {"role": "user", "content": fake.sentence(nb_words=15)}
        ]
        
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": messages,
            "temperature": random.uniform(0.1, 0.7)
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="multi_turn_chat",
            timeout=120,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")


class StressTestUser(BaseAPIUser):
    """
    User that performs stress testing with rapid requests.
    """
    
    wait_time = between(0.1, 0.5)  # Very short wait time
    
    @task(5)
    def rapid_requests(self):
        """
        Rapid fire requests to test rate limiting.
        """
        if not self.authenticated:
            return
            
        prompt = fake.sentence(nb_words=10)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 50
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="rapid_requests",
            timeout=60,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")
    
    @task(1)
    def cache_test(self):
        """
        Test caching by sending identical requests.
        """
        if not self.authenticated:
            return
            
        # Use the same prompt to test caching
        prompt = "What is the meaning of life?"
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1
        }
        
        with self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="cache_test",
            timeout=60,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 429:
                response.failure("Rate limited")
            else:
                response.failure(f"Unexpected status: {response.status_code}")


class MixedWorkloadUser(BaseAPIUser):
    """
    User that performs mixed workload testing.
    """
    
    @task(2)
    def simple_request(self):
        """
        Simple request.
        """
        if not self.authenticated:
            return
            
        prompt = fake.sentence(nb_words=5)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.5
        }
        
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="mixed_simple",
            timeout=60
        )
    
    @task(1)
    def complex_request(self):
        """
        Complex request.
        """
        if not self.authenticated:
            return
            
        prompt = fake.paragraph(nb_sentences=3)
        payload = {
            "model": random.choice(TEST_MODELS),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 500
        }
        
        self.client.post(
            "/v1/chat/completions",
            headers=self.headers,
            json=payload,
            name="mixed_complex",
            timeout=120
        )
    
    @task(1)
    def health_check(self):
        """
        Health check.
        """
        self.client.get("/v1/health", name="mixed_health", timeout=10)


# Event handlers for custom metrics
@events.request.add_listener
def on_request(request_type, name, response_time, response_length, response, context, exception, **kwargs):
    """
    Custom request event handler for additional metrics.
    """
    if exception:
        print(f"Request failed: {name} - {exception}")
    else:
        print(f"Request completed: {name} - {response_time}ms")


@events.user_error.add_listener
def on_user_error(user_instance, exception, tb, **kwargs):
    """
    Custom user error handler.
    """
    print(f"User error: {exception}")


# Test scenarios configuration
class TestScenarios:
    """
    Predefined test scenarios for different load testing needs.
    """
    
    @staticmethod
    def light_load():
        """
        Light load scenario: 10 users, 1-3 second wait time.
        """
        return {
            "users": 10,
            "spawn_rate": 2,
            "user_classes": [SimpleChatUser]
        }
    
    @staticmethod
    def medium_load():
        """
        Medium load scenario: 50 users, mixed workload.
        """
        return {
            "users": 50,
            "spawn_rate": 5,
            "user_classes": [SimpleChatUser, ComplexChatUser, MixedWorkloadUser]
        }
    
    @staticmethod
    def heavy_load():
        """
        Heavy load scenario: 100 users, stress testing.
        """
        return {
            "users": 100,
            "spawn_rate": 10,
            "user_classes": [StressTestUser, ComplexChatUser, ToolCallingUser]
        }
    
    @staticmethod
    def stress_test():
        """
        Stress test scenario: 200 users, rapid requests.
        """
        return {
            "users": 200,
            "spawn_rate": 20,
            "user_classes": [StressTestUser]
        }


# Utility functions for test configuration
def get_test_config(scenario: str = "medium") -> Dict[str, Any]:
    """
    Get test configuration for a specific scenario.
    
    Args:
        scenario: Test scenario name (light, medium, heavy, stress)
    
    Returns:
        Dictionary with test configuration
    """
    scenarios = {
        "light": TestScenarios.light_load(),
        "medium": TestScenarios.medium_load(),
        "heavy": TestScenarios.heavy_load(),
        "stress": TestScenarios.stress_test()
    }
    
    return scenarios.get(scenario, TestScenarios.medium_load())


def print_test_info():
    """
    Print test configuration information.
    """
    print("=" * 60)
    print("LLM API Gateway Load Testing Suite")
    print("=" * 60)
    print(f"Test Host: {TEST_HOST}")
    print(f"Client ID: {CLIENT_ID}")
    print(f"Available Models: {', '.join(TEST_MODELS)}")
    print("\nAvailable Test Scenarios:")
    print("- light: 10 users, simple requests")
    print("- medium: 50 users, mixed workload")
    print("- heavy: 100 users, stress testing")
    print("- stress: 200 users, rapid requests")
    print("\nUser Classes:")
    print("- SimpleChatUser: Basic chat completions")
    print("- ComplexChatUser: Complex prompts and streaming")
    print("- ToolCallingUser: Function calling requests")
    print("- StressTestUser: Rapid fire requests")
    print("- MixedWorkloadUser: Mixed request types")
    print("=" * 60)


if __name__ == "__main__":
    print_test_info()
