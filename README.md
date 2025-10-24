# LLM API Gateway

A high-performance API gateway optimized for Nvidia Run:AI self-hosted models, providing transparent monitoring and management for LLMaaS workloads. Built with FastAPI and designed for enterprise-scale deployments, it enables seamless OpenAI-compatible API calls while delivering comprehensive governance and observability.

## Architecture

```mermaid
graph TD
    A[Client] -->|OpenAI-Compatible API Request| B[API Gateway];
    B --> C{Auth & Rate Limit};
    C --> D{Cache Check & Redis};
    D --> F[Downstream LLMs];
    F --> G[Usage Tracking & PostgreSQL];
    D -->|Cache Hit| A;
    F -->|Response| A;
```

## Why This Gateway?

**For Clients:** No code changes - existing OpenAI-compatible API calls work transparently.\n

**For Administrators:** Centralized control, cost visibility, and security governance.

### Run:AI Optimization

- **Dynamic GPU Allocation**: Automatically scales GPU resources based on demand, optimizing performance and costs
- **Multi-Tenant Enterprise Security**: Built-in support for multiple clients with enterprise-grade authentication and authorization
- **Cost Optimization**: Intelligent resource management reduces infrastructure costs through efficient GPU utilization

## Features

- **Transparent Proxy**: Standard OpenAI-compatible API calls with added monitoring and control
- **Run:AI Optimized**: Leverages Nvidia Run:AI's dynamic GPU allocation and multi-tenant capabilities
- **Token Usage Tracking**: Per-client cost attribution and budget management
- **Intelligent Caching**: Redis-based response caching to reduce costs and improve performance
- **Enterprise Rate Limiting**: Per-client rate limiting with token bucket algorithm
- **Comprehensive Monitoring**: Unified logging and metrics for all LLMaaS interactions
- **Provider Flexibility**: Easy switching between providers without client changes

## Getting Started

### Prerequisites

- Python 3.8+
- Redis (for caching)
- PostgreSQL (for usage tracking)
- Run:AI platform access (recommended) or other OpenAI-compatible LLM provider

### Installation

1. **Clone and install:**
   ```bash
   git clone https://github.com/your-username/runai-inference-api-gateway.git
   cd runai-inference-api-gateway
   pip install -r requirements.txt
   ```

2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your LLM provider settings
   ```

3. **Run the application:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4 --loop uvloop --env-file .env
   ```

## Testing

**Unit Tests:**
```bash
pytest
```

**Stress Testing:**
```bash
locust
```
Open http://localhost:8089 to start testing with your API Gateway endpoint.

## License

This project is licensed under the MIT License.
