"""Small client for the SpreeAir partner API.

Docs: {SPREEAIR_BASE_URL without /api/v1}/docs
Every request sends the X-SpreeAir-Key header with your team key.
"""

import json
import os
from typing import Any

import httpx

from . import settings  # noqa: F401  (loads .env.local, the only source of keys)

# How long to wait for a response, in seconds.
TIMEOUT_S = 30.0


class SpreeAir:
    def __init__(self) -> None:
        base_url = os.getenv("SPREEAIR_BASE_URL", "").rstrip("/")
        key = os.getenv("SPREEAIR_KEY", "")
        if not base_url or not key:
            raise RuntimeError("SPREEAIR_BASE_URL und SPREEAIR_KEY in .env.local eintragen.")
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers={"X-SpreeAir-Key": key},
            timeout=TIMEOUT_S,
        )

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        return await self._send("GET", path, params=params)

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return await self._send("POST", path, json=body)

    async def _send(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        """Always returns {"status": <HTTP code>, "body": <response>}, even on errors."""
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            return {"status": None, "body": {"error": f"{type(error).__name__}: {error}"}}
        try:
            body = response.json()
        except ValueError:
            body = response.text
        return {"status": response.status_code, "body": body}

    async def close(self) -> None:
        await self._http.aclose()


def as_text(result: dict[str, Any]) -> str:
    """Result as compact text for the model."""
    return json.dumps(result, ensure_ascii=False)
