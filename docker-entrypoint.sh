#!/usr/bin/env bash
# Docker entrypoint for Aegis Discovery API
#
# Waits for PostgreSQL to be ready before starting the application.
# Runs Alembic migrations on startup to ensure schema is current.
#
# FIXED: Replaced unreliable `curl http://host:port` check with
#   proper pg_isready + nc TCP checks. The original curl to a
#   PostgreSQL port always fails (PG speaks its own protocol, not HTTP).

set -e

echo "=== Aegis Discovery MVP — Docker Entrypoint ==="

# ── Wait for PostgreSQL ────────────────────────────────────────────────
if [ "$AEGIS_STORE_BACKEND" = "postgres" ]; then
    DB_HOST=$(echo "$AEGIS_DATABASE_URL" | sed -n 's/.*@\([^:]*\):.*/\1/p')
    DB_PORT=$(echo "$AEGIS_DATABASE_URL" | sed -n 's/.*:\([0-9]*\)\/.*/\1/p')
    DB_USER=$(echo "$AEGIS_DATABASE_URL" | sed -n 's/.*:\/\/\([^:]*\):.*/\1/p')
    DB_NAME=$(echo "$AEGIS_DATABASE_URL" | sed -n 's/.*\/\([^?]*\).*/\1/p')

    # Override with explicit env vars if provided
    DB_HOST="${AEGIS_PG_HOST:-$DB_HOST}"
    DB_PORT="${AEGIS_PG_PORT:-$DB_PORT}"
    DB_USER="${AEGIS_PG_USER:-$DB_USER}"
    DB_NAME="${AEGIS_PG_DB:-$DB_NAME}"

    MAX_RETRIES="${AEGIS_PG_MAX_RETRIES:-60}"
    RETRY_INTERVAL="${AEGIS_PG_RETRY_INTERVAL:-3}"

    if [ -n "$DB_HOST" ] && [ -n "$DB_PORT" ]; then
        echo "Waiting for PostgreSQL at ${DB_HOST}:${DB_PORT}..."
        RETRY_COUNT=0

        while true; do
            RETRY_COUNT=$((RETRY_COUNT + 1))

            # Method 1: pg_isready (most reliable — verifies PG accepts connections)
            if command -v pg_isready &>/dev/null; then
                if pg_isready -h "$DB_HOST" -p "$DB_PORT" -U "${DB_USER:-aegis}" -d "${DB_NAME:-aegis_discovery}" -q 2>/dev/null; then
                    echo "  Attempt ${RETRY_COUNT}/${MAX_RETRIES} — pg_isready confirms PostgreSQL is ready!"
                    break
                fi
            # Method 2: nc TCP check (pg_isready not available)
            elif command -v nc &>/dev/null; then
                if nc -z "$DB_HOST" "$DB_PORT" 2>/dev/null; then
                    echo "  Attempt ${RETRY_COUNT}/${MAX_RETRIES} — TCP port ${DB_PORT} is open, PostgreSQL likely ready"
                    sleep 2
                    break
                fi
            # Method 3: bash /dev/tcp fallback
            elif (echo > /dev/tcp/"$DB_HOST"/"$DB_PORT") 2>/dev/null; then
                echo "  Attempt ${RETRY_COUNT}/${MAX_RETRIES} — TCP port ${DB_PORT} is open"
                sleep 2
                break
            fi

            if [ $RETRY_COUNT -ge $MAX_RETRIES ]; then
                echo ""
                echo "ERROR: PostgreSQL not ready after ${MAX_RETRIES} attempts. Exiting."
                echo ""
                echo "Troubleshooting:"
                echo "  1. Check if postgres container is running:    docker compose ps"
                echo "  2. Check postgres logs:                       docker compose logs postgres"
                echo "  3. Verify network:                            docker compose exec aegis-app ping postgres"
                echo "  4. Check port conflicts on host:              ss -tlnp | grep 5432"
                echo "  5. Reset everything (clears data):            docker compose down -v && docker compose up -d"
                exit 1
            fi
            echo "  Attempt ${RETRY_COUNT}/${MAX_RETRIES} — PostgreSQL not ready, retrying in ${RETRY_INTERVAL}s..."
            sleep "$RETRY_INTERVAL"
        done
        echo "PostgreSQL is ready!"
    fi

    # ── Run Alembic migrations ──────────────────────────────────────────
    echo "Running database migrations..."
    cd /app
    alembic upgrade head 2>/dev/null || {
        echo "WARNING: Alembic migration failed. Tables may already exist (this is OK for first run)."
        echo "The application will attempt to create tables on startup if needed."
    }
fi

# ── Print configuration summary ────────────────────────────────────────
echo ""
echo "Configuration:"
echo "  Store backend:   ${AEGIS_STORE_BACKEND:-postgres}"
echo "  API host:        ${AEGIS_API_HOST:-0.0.0.0}"
echo "  API port:        ${AEGIS_API_PORT:-8000}"
echo "  Langfuse:        ${AEGIS_LANGFUSE_ENABLED:-false}"
echo "  LangSmith:       ${AEGIS_LANGSMITH_TRACING_V2:-true}"
echo ""

# ── Execute the main command ───────────────────────────────────────────
exec "$@"
