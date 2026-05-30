# ── Stage 1: Build dependencies ──────────────────────────────────────────
FROM python:3.12-slim AS builder

# Install UV package manager
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Copy dependency specification first for layer caching
COPY pyproject.toml uv.lock ./

# Install dependencies into a virtual environment
RUN uv sync --frozen --no-dev --no-install-project

# Copy the application source
COPY . .

# Install the project itself
RUN uv sync --frozen --no-dev


# ── Stage 2: Runtime image ──────────────────────────────────────────────
FROM python:3.12-slim

# Labels for metadata
LABEL maintainer="Aegis Team"
LABEL description="Aegis Discovery MVP — AI Agent Discovery, Risk Scoring & Policy Recommendation Engine"
LABEL version="0.1.0"

# Install runtime system dependencies
# FIXED: Added postgresql-client (for pg_isready) and netcat-openbsd (for nc)
#   The original Dockerfile only had curl, which cannot check PostgreSQL readiness.
#   curl http://postgres:5432 always fails because PG speaks its own protocol, not HTTP.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    curl \
    postgresql-client \
    netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd -r aegis && useradd -r -g aegis -d /app -s /sbin/nologin aegis

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv

# Copy application code
COPY --from=builder /app /app

# Copy entrypoint script
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
RUN chmod +x /app/docker-entrypoint.sh

# Set path to use venv
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Create directory for any local data
RUN mkdir -p /app/data && chown -R aegis:aegis /app

# Switch to non-root user
USER aegis

# Expose the API port
EXPOSE 8000

# Health check — increased start-period for DB wait + migrations
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Default environment variables (can be overridden at runtime) ─────────
# Database
ENV AEGIS_STORE_BACKEND=postgres
ENV AEGIS_DATABASE_URL=postgresql+asyncpg://aegis:aegis@postgres:5432/aegis_discovery

# PostgreSQL wait configuration (used by entrypoint)
ENV AEGIS_PG_MAX_RETRIES=60
ENV AEGIS_PG_RETRY_INTERVAL=3

# API
ENV AEGIS_API_HOST=0.0.0.0
ENV AEGIS_API_PORT=8000

# Entrypoint with DB readiness check
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "aegis_discovery.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
