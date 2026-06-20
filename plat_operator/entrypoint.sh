#!/bin/bash
set -e

echo "[1/2] Starting kopf operator..."
kopf run /app/plat_operator/platform_operator.py --standalone > /tmp/kopf.log 2>&1 &
echo "  kopf PID=$!"

echo "[2/2] Starting FastAPI (asyncio loop)..."
export UVICORN_LOOP=asyncio
exec uvicorn plat_operator.api:app --host 0.0.0.0 --port 8000 --loop asyncio
