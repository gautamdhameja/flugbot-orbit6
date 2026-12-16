# SpreeAir rebooking hotline

A voice agent for the rebooking hotline of the fictional airline SpreeAir on a strike day at BER, built with
LiveKit and Deepslate for the Deepslate "Strike Day at BER" challenge.

## What the agent does

- **Speaks English and German.** It greets the caller straight away and then follows their language.
- **Identifies the caller.** It asks for the booking reference (e.g. P-1042), then confirms the last name. Without
  a reference, it identifies them by name and destination.
- **Solves the problem in the SpreeAir system.** It can rebook, book a hotel, issue a rail voucher, give lounge
  access to gold customers, or request a callback.
- **Books only after a clear yes.** It proposes one flight at a time and offers the others if the caller says no.
- **Follows the live rules.** The rules are checked in code before every change, and every change is read back
  from the API to confirm it.
- **Reacts to changes during the call.** If a flight is delayed or cancelled while the caller is on the line, the
  agent tells them, including right before and after a booking.
- **Stays on topic.** It only talks about the caller's own booking and politely declines small talk.
- **Ends cleanly.** The call hangs up 15 seconds after the caller is done. The model then writes a short hand-off
  note with a link to the full transcript.

## Quick start

Install the tools (macOS; on Linux see https://docs.livekit.io/home/self-hosting/local/):

```bash
brew install uv livekit livekit-cli
```

Enter your SpreeAir team key and Deepslate details. They are written to `.env.local`:

```bash
./configure.sh
```

Install dependencies and check the connection. It should print `ok` twice:

```bash
uv sync && uv run check.py
```

Start everything:

```bash
./start.sh
```

Open http://localhost:8000, click **Call** and allow the microphone.

The model `opal-v3.0-preview` must be enabled once for your Deepslate organisation: **Organization → Basic
Data → Experiments → Enable**.

For quick tests in the terminal, without the call page:

```bash
uv run agent.py console
```

## The call page

Next to the call button, the page shows:

- the live transcript
- the passenger on the line, with their booking and what changed during the call
- the agent's actions
- earlier calls from the same passenger
- the hand-off summary with a link to the full transcript

**Recent calls** reopens past calls. **Clear call history** (top right) deletes the local call logs; bookings in
the SpreeAir system are not changed.

## Settings

Everything is in `.env.local`, which is the only place keys and settings are read from. `.env.example` lists them
all with explanations. The ones you are most likely to change:

| Setting | Default | What it does |
|---|---|---|
| `DEEPSLATE_MODEL` | `opal-v3.0-preview` | Voice model |
| `HANGUP_AFTER_S` | `15` | Seconds until the call hangs up after the caller is done; 0 turns it off |
| `BARGE_IN_DBFS`, `BARGE_IN_MS` | `-32`, `400` | How loud and how long the caller must speak to interrupt the agent |
| `DEEPSLATE_VAD_*` | | Speech detection: how sure, how long, how loud |
| `AGENT_AUDIO_BUFFER_MS` | `200` | Audio buffered before the agent speaks, against choppy playback |
| `AGENT_VOLUME_DBFS` | `-20` | The agent's speaking volume |
| `LIVE_CHECK_INTERVAL_S` | `45` | How often the agent checks for changes during a call |
| `DEEPSLATE_TOOL_KEEPALIVE` | `1` | Short status lines while a tool runs |
| `DEEPSLATE_SPECULATIVE_TOOLS` | `find_alternative_flights` | Read-only tools that may start before the caller finishes |
| `DEEPSLATE_ASYNC_TOOLS` | `0` | Provisional tool answers after 2 s; off because it also affects bookings |
| `TRANSCRIPT_BASE_URL` | `http://localhost:8000` | Base of the transcript link in hand-off notes |

To use LiveKit Cloud instead of the local server, set `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`
from your cloud project.

## Files

| File | Purpose |
|---|---|
| `agent.py` | The agent: prompt, tools and rule checks, call start and end |
| `bargein.py` | Keeps echo, coughs and noise from interrupting the agent |
| `loudness.py` | Keeps the agent's volume steady and smooth |
| `call_log.py` | One log per call in `logs/calls/`, and the hand-off summary |
| `web.py`, `web/index.html` | The call page and transcript pages |
| `spreeair.py` | Small client for the SpreeAir API |
| `settings.py` | Loads `.env.local` |
| `configure.sh`, `check.py`, `start.sh` | Setup, connection check, start everything |

## Links

- SpreeAir API docs: https://spreeair-production.up.railway.app/docs
- Agent Desk, with your team's data and audit log (log in with the team key):
  https://spreeair-production.up.railway.app/desk
