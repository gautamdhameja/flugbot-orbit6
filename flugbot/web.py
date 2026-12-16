"""Small web page for calling the agent from the browser: http://localhost:8000

Serves static/index.html: the call button and, next to it, a passenger panel with the current status, what changed in
the call and earlier calls of the same passenger. Started by scripts/start.sh.

    /token                 LiveKit token for a new room
    /api/calls             all calls, newest first (from logs/calls/)
    /api/call?room=...     one call with passenger details, by room name or ?file=
    /api/passenger/{pnr}   the passenger read live from the SpreeAir API (cached, the API is rate limited)
    /transcript/{file}     the full transcript of one call, as a readable page (linked from hand-off notes)
"""

import html
import os
import secrets
import time
from pathlib import Path

from aiohttp import web
from . import settings  # noqa: F401  (loads .env.local, the only source of keys)
from livekit import api

from . import call_log

_here = Path(__file__).resolve().parent

PORT = int(os.getenv("WEB_PORT", "8000"))
LIVE_CACHE_S = 30  # one live API read per passenger per 30 s at most, so the agent is not rate limited
_live_cache: dict[str, tuple[float, dict]] = {}


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(_here / "static" / "index.html")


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
            note = call_log.handoff_note(other_entries, pnr)
            earlier.append({**other, "summary": note["text"] if note else call_log.summarize(other_entries, pnr, other["file"], 600),
                            "transcript_url": f"/transcript/{other['file']}"})
    return {
        "pnr": pnr,
        "at_start": first,
        "latest": latest,
        "latest_time": latest_entry["time"] if latest_entry else None,
        "changes": changes,
        "handoff": (note := call_log.handoff_note(entries, pnr)) and note["text"] or call_log.summarize(entries, pnr, file),
        "handoff_by_model": bool(note),
        "transcript_url": f"/transcript/{file}",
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


async def transcript(request: web.Request) -> web.Response:
    """The full transcript of one call, readable for a colleague who follows the link in a hand-off note."""
    file = request.match_info["file"]
    if "/" in file or ".." in file or not file.endswith(".jsonl"):
        raise web.HTTPNotFound()
    try:
        entries = call_log.read(file)
    except FileNotFoundError:
        raise web.HTTPNotFound(text="This call log no longer exists (the call history may have been cleared).")
    rows = []
    for e in entries:
        if e["kind"] == "said":
            who = "Caller" if e.get("role") == "user" else "Agent"
            rows.append(f'<p class="{who.lower()}"><time>{html.escape(e["time"][11:19])}</time> <b>{who}:</b> '
                        f'{html.escape(e.get("text") or "")}</p>')
        elif e["kind"] == "handoff":
            rows.append(f'<pre class="note"><b>Hand-off note</b>\n{html.escape(e.get("text") or "")}</pre>')
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Transcript {html.escape(file)}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#18222d}}
p{{margin:.4rem 0;padding:.4rem .7rem;border-left:3px solid #c9d3dd}} p.agent{{border-color:#1d4e89;background:#e7eef7}}
time{{color:#5b6b7a;font-variant-numeric:tabular-nums}} pre.note{{white-space:pre-wrap;background:#fdf3d0;padding:.7rem;
border-radius:8px}}</style></head><body><h1>Call transcript</h1><p style="border:0;padding:0;color:#5b6b7a">
{html.escape(file)}</p>{''.join(rows) or '<p>No conversation was logged.</p>'}</body></html>"""
    return web.Response(text=page, content_type="text/html")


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
app.router.add_get("/transcript/{file}", transcript)
app.router.add_post("/api/calls/clear", clear_calls)

if __name__ == "__main__":
    print(f"Call page: http://localhost:{PORT}")
    web.run_app(app, host="127.0.0.1", port=PORT, print=None)
