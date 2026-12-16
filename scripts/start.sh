#!/usr/bin/env bash
# Starts the local LiveKit server (only if LIVEKIT_URL points to localhost), the call page and the agent.
# Ctrl+C stops everything.
set -euo pipefail
cd "$(dirname "$0")/.."

if grep -q '^LIVEKIT_API_SECRET=$' .env.local; then
  # Own random secret, because the local LiveKit server is reachable on the network.
  secret="$(openssl rand -hex 24)"
  awk -v s="$secret" '/^LIVEKIT_API_SECRET=$/ { print "LIVEKIT_API_SECRET=" s; next } { print }' .env.local > .env.local.tmp
  mv .env.local.tmp .env.local
  echo "LIVEKIT_API_SECRET in .env.local erzeugt."
fi

set -a; source .env.local; set +a
trap 'kill ${WEB_PID:-} ${SERVER_PID:-} 2>/dev/null' EXIT

if [[ "$LIVEKIT_URL" == *localhost* || "$LIVEKIT_URL" == *127.0.0.1* ]]; then
  export LIVEKIT_KEYS="${LIVEKIT_API_KEY}: ${LIVEKIT_API_SECRET}"
  mkdir -p logs
  livekit-server --config config/livekit.yaml > logs/livekit-server.log 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 30); do
    curl -sf http://localhost:7880 >/dev/null && break
    sleep 0.5
  done
  echo "LiveKit-Server läuft auf ${LIVEKIT_URL} (Log: logs/livekit-server.log)"
fi

uv run -m flugbot.web &
WEB_PID=$!

uv run -m flugbot.agent dev
