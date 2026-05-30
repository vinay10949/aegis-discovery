#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────
# Aegis Discovery — PostgreSQL Connection Diagnostic Script
#
# Run this to diagnose why the app container cannot connect to PostgreSQL.
# Usage:  bash diagnose-postgres.sh
# ──────────────────────────────────────────────────────────────────────

set -uo pipefail

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   Aegis Discovery — PostgreSQL Connection Diagnostic        ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ── Step 1: Check if Docker Compose is running ─────────────────────
echo "━━━ Step 1: Docker Compose Status ━━━"
if ! command -v docker &>/dev/null; then
    echo "❌ Docker is not installed or not in PATH"
    exit 1
fi

if docker compose version &>/dev/null; then
    COMPOSE_CMD="docker compose"
elif docker-compose version &>/dev/null; then
    COMPOSE_CMD="docker-compose"
else
    echo "❌ Neither 'docker compose' nor 'docker-compose' is available"
    exit 1
fi

echo "✅ Using: $COMPOSE_CMD"
echo ""

# ── Step 2: List running containers ────────────────────────────────
echo "━━━ Step 2: Container Status ━━━"
$COMPOSE_CMD ps -a 2>/dev/null || docker ps -a --filter "name=aegis" 2>/dev/null
echo ""

# ── Step 3: Check PostgreSQL container specifically ────────────────
echo "━━━ Step 3: PostgreSQL Container Details ━━━"
PG_CONTAINER=$(docker ps -a --filter "name=postgres" --format "{{.Names}}" 2>/dev/null | head -1)

if [ -z "$PG_CONTAINER" ]; then
    echo "❌ No PostgreSQL container found!"
    echo "   Try: $COMPOSE_CMD up -d postgres"
else
    PG_STATUS=$(docker inspect --format='{{.State.Status}}' "$PG_CONTAINER" 2>/dev/null)
    echo "Container: $PG_CONTAINER"
    echo "Status:    $PG_STATUS"

    if [ "$PG_STATUS" != "running" ]; then
        echo "❌ PostgreSQL container is NOT running!"
        echo "   Logs:"
        docker logs --tail 50 "$PG_CONTAINER" 2>/dev/null
    else
        echo "✅ PostgreSQL container is running"
        echo ""
        echo "Recent logs (last 20 lines):"
        docker logs --tail 20 "$PG_CONTAINER" 2>/dev/null
    fi
fi
echo ""

# ── Step 4: Check PostgreSQL health ────────────────────────────────
echo "━━━ Step 4: PostgreSQL Health Check ━━━"
if [ -n "$PG_CONTAINER" ]; then
    docker exec "$PG_CONTAINER" pg_isready -U aegis -d aegis_discovery 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "✅ pg_isready reports PostgreSQL is accepting connections"
    else
        echo "❌ pg_isready reports PostgreSQL is NOT accepting connections"
        echo "   This usually means PostgreSQL is still starting up or crashed."
    fi
fi
echo ""

# ── Step 5: Check network connectivity ─────────────────────────────
echo "━━━ Step 5: Network Connectivity ━━━"
APP_CONTAINER=$(docker ps -a --filter "name=aegis-app" --format "{{.Names}}" 2>/dev/null | head -1)

if [ -n "$APP_CONTAINER" ]; then
    APP_STATUS=$(docker inspect --format='{{.State.Status}}' "$APP_CONTAINER" 2>/dev/null)
    if [ "$APP_STATUS" = "running" ]; then
        echo "Testing connectivity from app container to postgres..."
        docker exec "$APP_CONTAINER" sh -c "nc -z postgres 5432 && echo '✅ TCP connection to postgres:5432 succeeded' || echo '❌ TCP connection to postgres:5432 FAILED'" 2>/dev/null

        docker exec "$APP_CONTAINER" sh -c "pg_isready -h postgres -p 5432 -U aegis -d aegis_discovery 2>/dev/null && echo '✅ pg_isready from app container succeeded' || echo '❌ pg_isready from app container FAILED'" 2>/dev/null
    else
        echo "⚠️  App container ($APP_CONTAINER) is not running (status: $APP_STATUS)"
        echo "   Cannot test connectivity from app to postgres."
    fi
else
    echo "⚠️  No app container found. Cannot test inter-container connectivity."
fi
echo ""

# ── Step 6: Check Docker network ───────────────────────────────────
echo "━━━ Step 6: Docker Network ━━━"
AEGIS_NET=$(docker network ls --filter "name=aegis" --format "{{.Name}}" 2>/dev/null | head -1)
if [ -n "$AEGIS_NET" ]; then
    echo "Network found: $AEGIS_NET"
    docker network inspect "$AEGIS_NET" --format '{{range .Containers}}{{.Name}}: {{.IPv4Address}}{{"\n"}}{{end}}' 2>/dev/null
else
    echo "❌ No 'aegis' Docker network found!"
    echo "   Try: $COMPOSE_CMD up -d (this creates the network)"
fi
echo ""

# ── Step 7: Check volume ───────────────────────────────────────────
echo "━━━ Step 7: PostgreSQL Volume ━━━"
PG_VOLUME=$(docker volume ls --filter "name=postgres" --format "{{.Name}}" 2>/dev/null | head -1)
if [ -n "$PG_VOLUME" ]; then
    echo "Volume found: $PG_VOLUME"
    docker volume inspect "$PG_VOLUME" --format 'Mountpoint: {{.Mountpoint}}' 2>/dev/null
    echo ""
    echo "⚠️  If PostgreSQL keeps failing to start, the volume may be corrupted."
    echo "   To reset: $COMPOSE_CMD down -v && $COMPOSE_CMD up -d"
else
    echo "No PostgreSQL volume found (this is normal on first run)."
fi
echo ""

# ── Summary & Recommendations ──────────────────────────────────────
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║   Summary & Recommendations                                 ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Common fixes for 'PostgreSQL not ready' errors:"
echo ""
echo "  1. RESET EVERYTHING (nuclear option):"
echo "     $COMPOSE_CMD down -v"
echo "     $COMPOSE_CMD up -d"
echo ""
echo "  2. CHECK POSTGRES LOGS for specific errors:"
echo "     docker logs aegis-postgres"
echo ""
echo "  3. CHECK PORT CONFLICTS (if another PG is running on 5432):"
echo "     ss -tlnp | grep 5432"
echo "     # Or change the port in docker-compose.yml:"
echo "     # ports: \"15432:5432\"  # use 15432 on host"
echo ""
echo "  4. ENSURE PROPER SHUTDOWN before restarting:"
echo "     $COMPOSE_CMD down      # (no -v, preserves data)"
echo "     $COMPOSE_CMD up -d"
