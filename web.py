"""Small web page for calling the agent from the browser: http://localhost:8000

Serves web/index.html: the call button and, next to it, a passenger panel with the current status, what changed in
the call and earlier calls of the same passenger. Started by start.sh.

    /token                 LiveKit token for a new room
    /api/calls             all calls, newest first (from logs/calls/)
    /api/call?room=...     one call with passenger details, by room name or ?file=
    /api/passenger/{pnr}   the passenger read live from the SpreeAir API (cached, the API is rate limited)
"""

import os
import secrets
import time
from pathlib import Path

from aiohttp import web
import settings  # noqa: F401  (loads .env.local, the only source of keys)
from livekit import api

import call_log

_here = Path(__file__).resolve().parent

PORT = int(os.getenv("WEB_PORT", "8000"))
LIVE_CACHE_S = 30  # one live API read per passenger per 30 s at most, so the agent is not rate limited
_live_cache: dict[str, tuple[float, dict]] = {}


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(_here / "web" / "index.html")


async def token(_: web.Request) -> web.Response:
    room = f"hotline-{secrets.token_hex(3)}"
    jwt = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(f"anrufer-{secrets.token_hex(3)}")
        .with_name("Anrufer")
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .to_jwt()
    )
    return web.json_response({"url": os.environ["LIVEKIT_URL"], "token": jwt, "room": room})


async def calls(_: web.Request) -> web.Response:
    return web.json_response({"calls": call_log.all_calls()})


def _passenger_view(pnr: str, file: str, entries: list[dict], every_call: list[dict]) -> dict:
    """Everything the panel shows about one passenger of a call."""
    known = [e for e in entries if e.get("pnr") == pnr and e["kind"] in ("identified", "change")]
    first = next((e.get("booking") for e in known if e["kind"] == "identified"), None)
    latest_entry = next((e for e in reversed(known) if e.get("after") or e.get("booking")), None)
    latest = (latest_entry.get("after") or latest_entry.get("booking")) if latest_entry else None
    changes = [{"time": e["time"], "action": e.get("action"), "changed": e.get("changed", {})}
               for e in entries if e["kind"] == "change" and e.get("pnr") == pnr]
    earlier = []
    for other in every_call:
        if other["file"] != file and pnr in other["pnrs"] and (other["started"] or "") < (entries[0]["time"] if entries else ""):
            other_entries = call_log.read(other["file"])
            earlier.append({**other, "summary": call_log.summarize(other_entries, pnr, other["file"], 600)})
    return {
        "pnr": pnr,
        "at_start": first,
        "latest": latest,
        "latest_time": latest_entry["time"] if latest_entry else None,
        "changes": changes,
        "handoff": call_log.summarize(entries, pnr, file),
        "earlier_calls": earlier,
    }


async def clear_calls(request: web.Request) -> web.Response:
    """Delete the local call logs (transcripts, actions, hand-off context). The SpreeAir data is not touched.
    The call running on the page, if any, keeps its log."""
    try:
        body = await request.json()
    except ValueError:
        body = {}
    removed = call_log.clear(keep_room=(body or {}).get("keep_room"))
    _live_cache.clear()
    return web.json_response({"removed": removed})


async def call(request: web.Request) -> web.Response:
    every_call = call_log.all_calls()
    file = request.query.get("file")
    room = request.query.get("room")
    if room and not file:
        file = next((c["file"] for c in every_call if c["file"].endswith(f"-{room}.jsonl")), None)
    if not file and not room and every_call:
        file = every_call[0]["file"]  # no call chosen: the most recent one
    if not file:
        return web.json_response({"call": None})
    try:
        entries = call_log.read(file)
    except FileNotFoundError:
        return web.json_response({"call": None}, status=404)
    overview = call_log.overview(file, entries)
    return web.json_response({
        "call": overview,
        "transcript": [{"time": e["time"], "role": e.get("role"), "text": e.get("text")} for e in entries if e["kind"] == "said"],
        "tools": [{"time": e["time"], "name": e.get("name"), "outcome": call_log._tool_outcome(e.get("result", ""))}
                  for e in entries if e["kind"] == "tool"],
        "passengers": [_passenger_view(pnr, file, entries, every_call) for pnr in overview["pnrs"]],
    })


async def passenger(request: web.Request) -> web.Response:
    pnr = request.match_info["pnr"].upper()
    cached = _live_cache.get(pnr)
    if cached and time.monotonic() - cached[0] < LIVE_CACHE_S:
        return web.json_response({**cached[1], "cached": True})
    from spreeair import SpreeAir  # only needed here; keeps the call page working without a team key

    client = SpreeAir()
    flights = {}
    try:
        result = await client.get(f"/passagiere/{pnr}")
        record = result["body"] if result["status"] == 200 and isinstance(result["body"], dict) else None
        if record and record.get("ziel"):
            # The passenger's original and current flight, with status and free seats, from the destination's list.
            listing = await client.get("/fluege", {"ziel": record["ziel"]})
            if listing["status"] == 200 and isinstance(listing["body"], dict):
                wanted = {record.get("ursprungsflug"), record.get("aktuellerFlug")} - {None}
                flights = {f["flugNr"]: f for f in listing["body"].get("fluege", []) if f.get("flugNr") in wanted}
    finally:
        await client.close()
    data = {"status": result["status"], "record": record, "flights": flights,
            "error": None if record else result["body"], "read_at": time.strftime("%H:%M:%S")}
    if result["status"] == 200:
        _live_cache[pnr] = (time.monotonic(), data)
    return web.json_response({**data, "cached": False})


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/token", token)
app.router.add_get("/api/calls", calls)
app.router.add_get("/api/call", call)
app.router.add_get("/api/passenger/{pnr}", passenger)
app.router.add_post("/api/calls/clear", clear_calls)

if __name__ == "__main__":
    print(f"Call page: http://localhost:{PORT}")
    web.run_app(app, host="127.0.0.1", port=PORT, print=None)
