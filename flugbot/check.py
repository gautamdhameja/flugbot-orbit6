"""Checks that .env.local is correct and the SpreeAir API is reachable. Changes nothing.

    uv run -m flugbot.check
"""

import asyncio

from . import settings  # noqa: F401  (loads .env.local, the only source of keys)

from .spreeair import SpreeAir



async def main() -> None:
    api = SpreeAir()
    try:
        for path in ("/regeln", "/lage"):
            result = await api.get(path)
            ok = "ok    " if result["status"] == 200 else "FEHLER"
            print(f"{ok} GET {path}: {result['status']}")
            if result["status"] != 200:
                print(f"       {result['body']}")
    finally:
        await api.close()


asyncio.run(main())
