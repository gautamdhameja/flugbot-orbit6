#!/usr/bin/env bash
# Prints a token for joining the room from a browser or other client (valid for 24 hours).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env.local; set +a
export LK_NO_SKILLS_PROMPT=1
ROOM="${1:-hotline}"
echo "Server-URL: ${LIVEKIT_URL}"
echo "Token:"
lk token create --api-key "$LIVEKIT_API_KEY" --api-secret "$LIVEKIT_API_SECRET" \
  --join --room "$ROOM" --identity "anrufer-$RANDOM" --valid-for 24h 2>&1 | grep "^Access token" | sed -E 's/^Access token: *//'
