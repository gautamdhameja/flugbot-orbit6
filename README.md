# SpreeAir Starter: Strike Day at BER

Starter for the Deepslate GmbH challenge. You build the rebooking hotline of the airline SpreeAir as a voice agent
with LiveKit and Deepslate. By the end of a call, something must actually have happened in the system: a rebooking,
a hotel, a rail voucher, or a callback. An agent that merely claims success does not count.

The agent speaks English and German via Deepslate (it follows the caller's language), with a calm tone and patient turn-taking. Coughs, sneezes and background noise don't cut it off: speech detection is tuned with `DEEPSLATE_VAD_CONFIDENCE`, `DEEPSLATE_VAD_START_MS` and `DEEPSLATE_VAD_MIN_VOLUME` in `.env.local`, and the call page cleans the microphone audio. During a call it keeps re-checking the caller's booking, their flights and the rules (`LIVE_CHECK_INTERVAL_S`), re-checks right before and after every booking, and tells the caller when something changes. Rules from the live `/regeln` are enforced in code where possible (reserved seats for connection passengers and children travelling alone, the hotel stop, lounge access for GOLD customers via `POST /lounge`) and switch on and off when the rules change. A flight is only booked after the agent proposed it (`propose_flight`) and the caller said yes; a no (`caller_declined_flight`) brings up the other options. When the caller is done, the call hangs up by itself after 15 seconds (`HANGUP_AFTER_S`); at the end the model writes a short hand-off note (what the caller asked for, what was done, what is open) with a link to the full transcript (`/transcript/<file>` on the call page). Deepslate experiments: tool keepalive and speculative `find_alternative_flights` are on, async tools off (see `.env.example`). Its tools cover the whole API:
look up a booking by PNR and then verify the last name (or identify by name and destination), alternative flights, rebooking, hotel, rail voucher and
callback. Each tool checks the strike rules in code before it changes anything, acts only on passengers looked up
and flights offered in the same call, and re-reads the passenger after every write to check the change shows up.
Every call is logged to `logs/calls/` (what was said, plus each tool call and its API result). At the start of every call the agent loads the live
rules (`/regeln`) and situation reports (`/lage`) into its system prompt.

## Quick start with Claude Code

Tell your Claude Code:

> Clone https://github.com/david-jankowski/spreeair-starter and set it up according to CLAUDE.md.

Claude checks the tools, installs the dependencies, and walks you through the credentials. You enter the keys
yourself with `./configure.sh`, not in the chat. Other coding assistants: have them read `CLAUDE.md`.

To do it by hand, follow the steps below.

## What you need

- your team key for the SpreeAir API (`SPREEAIR_KEY`), which you get from the organizers
- your own account on the Deepslate platform. There you will find the Vendor ID, Organization ID, API Key and
  the ID of a voice (`DEEPSLATE_*`)
- the language model `opal-v3.0-preview`, enabled for your organization (see below)
- the links:
  - API docs: https://spreeair-production.up.railway.app/docs
  - Agent Desk (your data and the audit log, live; log in with the team key): https://spreeair-production.up.railway.app/desk

## Prerequisites

Tested on macOS with Homebrew:

```bash
brew install uv livekit livekit-cli
```

Linux: `uv` from https://docs.astral.sh/uv/ and the LiveKit server plus CLI from https://docs.livekit.io/home/self-hosting/local/.
Windows: easiest via WSL.

## Setup

```bash
./configure.sh
```

The script creates `.env.local` and asks for the team key and your Deepslate details. Paste, press Enter. Keys are
not shown while pasting; pressing Enter without input keeps the existing value. You can also fill in `.env.local`
by hand (template: `.env.example`). Leave `LIVEKIT_API_SECRET` empty; `start.sh` generates it on first start.

The starter uses the model `opal-v3.0-preview` (`DEEPSLATE_MODEL` in `.env.local`). Preview models must be enabled
once for your organization, otherwise Deepslate rejects the connection: on the Deepslate platform open
**Organization → Basic Data**, and in the **Experiments** card click **Enable** next to the model and confirm.

Then:

```bash
uv sync
```

```bash
uv run check.py
```

`check.py` queries `/regeln` (rules) and `/lage` (current situation) and changes nothing. Two `ok` lines mean your
key and connection are working.

## Talking to the agent

**In the browser (for the demo):**

```bash
./start.sh
```

This starts a local LiveKit server, the call page, and the agent. Then open http://localhost:8000, click
**Call** and allow the microphone. The agent joins the room and greets you. Each call gets its own room.

The same page is the agent console for the demo. Next to the call button it shows the passenger on the line: their
booking and current status, what changed during the call, earlier calls with the same PNR, the agent's actions, and
a hand-off summary for a colleague. Click a call under **Recent calls** to look at it again later. The panel reads
the call logs in `logs/calls/`; **Refresh from API** reads the passenger live (at most once per 30 seconds, because
the API is rate limited). **Clear call history** (top right) deletes the stored call logs after a confirmation; a call in
progress keeps its log, and bookings in the SpreeAir system are not changed.

On first start, macOS asks whether `livekit-server` may accept incoming connections: allow it. After switching
Wi-Fi networks, restart `start.sh`.

`./token.sh` additionally prints a token in case you want to test with a different LiveKit client.

**In the terminal (quick testing, no server):**

```bash
uv run agent.py console
```

## Files

| File | Purpose |
|---|---|
| `agent.py` | The agent: instructions (`INSTRUCTIONS`), tools, session startup |
| `spreeair.py` | Small client for the API; sends the key along |
| `settings.py` | Loads `.env.local`, the only source of keys and settings; it overrides anything set in the shell |
| `loudness.py` | Levels the agent's speaking volume so it stays the same across turns and calls (`AGENT_VOLUME_DBFS`) |
| `CLAUDE.md` | Instructions for Claude Code and other coding assistants |
| `configure.sh` | Asks for the team key and Deepslate details and writes them to `.env.local` |
| `check.py` | Checks `.env.local` and the connection |
| `start.sh` | Local LiveKit server, call page and agent; Ctrl+C stops everything |
| `web.py`, `web/index.html` | Call page and agent console at http://localhost:8000 |
| `call_log.py` | Writes one log per call to `logs/calls/` and builds the hand-off summary for callbacks |
| `token.sh` | Token for other LiveKit clients |
| `livekit.yaml` | Configuration of the local LiveKit server |

## Your own tools

Each tool is a method decorated with `@function_tool()` in the `Hotline` class. The docstring and the `Args` are
what the model learns about the tool. Return the API result as text, including errors:

```python
@function_tool()
async def my_tool(self, context: RunContext, parameter: str) -> str:
    """What the tool does.

    Args:
        parameter: What the parameter means
    """
    return as_text(await self.api.get("/path", {"parameter": parameter}))
```

The available endpoints are listed under `/docs`. Note that the SpreeAir API itself uses German paths and field
names (e.g. `/passagiere`, `passagierId`).

## LiveKit Cloud instead of local

If you prefer LiveKit Cloud: set `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in `.env.local` from
your cloud project. `start.sh` then does not start a local server, only the call page and the agent.
