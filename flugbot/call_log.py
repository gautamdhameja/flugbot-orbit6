"""Call logs: one JSON-lines file per call in logs/calls/, written by the agent and read by the dashboard.

Each line is one entry with "time" and "kind":
    start       rules and situation reports loaded for the call
    said        role ("user" or "assistant") and text
    tool        name, arguments and the result the model received
    identified  pnr and the booking as read from the API
    change      pnr, action, changed fields {field: [before, after]} and the record after the change
    end         the call ended

Use it to check that everything the agent told a caller came from the API, to hand a call over to a colleague, and
to see earlier calls of the same passenger. logs/ is not committed.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BERLIN = ZoneInfo("Europe/Berlin")
FOLDER = Path(__file__).resolve().parent.parent / "logs" / "calls"
_SAFE_NAME = re.compile(r"^[\w.-]+\.jsonl$")


class CallLog:
    def __init__(self, room: str) -> None:
        FOLDER.mkdir(parents=True, exist_ok=True)
        self.path = FOLDER / f"{datetime.now(BERLIN):%Y%m%d-%H%M%S}-{re.sub(r'[^A-Za-z0-9_-]', '', room)}.jsonl"
        self.entries: list[dict] = []
        self._written = False

    def write(self, kind: str, **data) -> None:
        entry = {"time": datetime.now(BERLIN).isoformat(timespec="seconds"), "kind": kind, **data}
        self.entries.append(entry)
        if self._written and not self.path.exists():
            return  # the history was cleared: don't bring back a stub of this call from late events
        self._written = True
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def attach(self, session) -> None:
        """Log what is said and every tool call of a LiveKit AgentSession."""

        @session.on("conversation_item_added")
        def _said(ev) -> None:
            text = getattr(ev.item, "text_content", None)
            if text:
                self.write("said", role=getattr(ev.item, "role", "?"), text=text)

        @session.on("function_tools_executed")
        def _tools(ev) -> None:
            for call, output in ev.zipped():
                self.write("tool", name=call.name, arguments=call.arguments, result=output.output)

    def handoff_context(self, pnr: str, max_chars: int = 1200) -> str:
        """Short plain-text facts of this call for a colleague who takes over: who, status at the start, what was
        done and changed, and the transcript link."""
        return summarize(self.entries, pnr, self.path.name, max_chars)


def _tool_outcome(result: str) -> str:
    """One short phrase for a tool result, e.g. 'rebooked', 'refused: The flight is cancelled.'"""
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return str(result)[:80]
    if not isinstance(data, dict):
        return str(data)[:80]
    for key in ("rebooked", "booked", "issued", "created", "found", "identified", "ok"):
        if key in data:
            if data[key]:
                return key
            return f"refused: {data.get('reason', 'no reason given')}"[:160]
    if "flights" in data:
        flights = data["flights"]
        return f"{len(flights)} flight(s) offered: " + ", ".join(
            f"{f.get('flight_number')} {f.get('date')} {f.get('departure')}" for f in flights[:4] if isinstance(f, dict)
        )
    return "done"


TRANSCRIPT_BASE_URL = os.getenv("TRANSCRIPT_BASE_URL") or f"http://localhost:{os.getenv('WEB_PORT', '8000')}"


def transcript_link(file_name: str) -> str:
    """Where a colleague can read the full transcript of a call (served by web.py)."""
    return f"{TRANSCRIPT_BASE_URL}/transcript/{file_name}"


def handoff_note(entries: list[dict], pnr: str | None) -> dict | None:
    """The latest hand-off note the model wrote for this passenger (or for the call, if nobody was identified)."""
    return next((e for e in reversed(entries) if e["kind"] == "handoff" and (pnr is None or e.get("pnr") in (pnr, None))),
                None)


def summarize(entries: list[dict], pnr: str, file_name: str, max_chars: int = 1200) -> str:
    """Facts-only fallback for when the model has not written a hand-off note (yet): who, status, what was done and
    changed. No transcript; that is behind the link."""
    booking = next((e.get("booking") for e in entries if e["kind"] == "identified" and e.get("pnr") == pnr), None) or {}
    lines = [f"Passenger {pnr}: {booking.get('vorname', '?')} {booking.get('nachname', '?')}, to {booking.get('ziel', '?')}."]
    if booking:
        lines.append(f"Status at start of call: {booking.get('status')}, current flight {booking.get('aktuellerFlug')}.")
    actions = [f"{e['name']}: {_tool_outcome(e.get('result', ''))}" for e in entries
               if e["kind"] == "tool" and e.get("name") not in ("look_up_booking", "verify_last_name", "not_the_caller")]
    if actions:
        lines.append("Done in this call: " + "; ".join(actions[-6:]) + ".")
    changes = [f"{e.get('action')}: " + ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in e.get("changed", {}).items())
               for e in entries if e["kind"] == "change" and e.get("pnr") == pnr and e.get("changed")]
    if changes:
        lines.append("Changed in the system: " + "; ".join(changes) + ".")
    lines.append(f"Full transcript: {transcript_link(file_name)}")
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


# --- reading, for the dashboard ---

def read(name: str) -> list[dict]:
    """Entries of one call log by file name. Raises FileNotFoundError for anything that is not a call log."""
    path = FOLDER / name
    if not _SAFE_NAME.match(name) or path.parent != FOLDER or not path.is_file():
        raise FileNotFoundError(name)
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue  # a line being written right now
    return entries


def overview(name: str, entries: list[dict]) -> dict:
    """Short description of a call for lists: when, who, whether it is still running."""
    identified = [e for e in entries if e["kind"] == "identified"]
    last = entries[-1]["time"] if entries else None
    ended = any(e["kind"] == "end" for e in entries)
    live = False
    if last and not ended:
        live = (datetime.now(BERLIN) - datetime.fromisoformat(last)).total_seconds() < 15 * 60
    return {
        "file": name,
        "started": entries[0]["time"] if entries else None,
        "last": last,
        "live": live,
        "pnrs": list(dict.fromkeys(e.get("pnr") for e in identified)),
        "names": list(dict.fromkeys(f"{e['booking'].get('vorname')} {e['booking'].get('nachname')}"
                                    for e in identified if e.get("booking"))),
        "changes": sum(1 for e in entries if e["kind"] == "change"),
    }


def clear(keep_room: str | None = None) -> int:
    """Delete the local call logs. The log of keep_room (the call running on the page) stays. Returns how many."""
    if not FOLDER.is_dir():
        return 0
    keep = f"-{re.sub(r'[^A-Za-z0-9_-]', '', keep_room)}.jsonl" if keep_room else None
    removed = 0
    for path in FOLDER.glob("*.jsonl"):
        if keep and path.name.endswith(keep):
            continue
        path.unlink(missing_ok=True)
        removed += 1
    return removed


def all_calls() -> list[dict]:
    """Overview of every call, newest first."""
    if not FOLDER.is_dir():
        return []
    calls = []
    for path in sorted(FOLDER.glob("*.jsonl"), reverse=True):
        try:
            calls.append(overview(path.name, read(path.name)))
        except FileNotFoundError:
            continue
    return calls
