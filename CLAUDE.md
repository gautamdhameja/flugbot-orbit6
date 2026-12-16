# CLAUDE.md: SpreeAir Starter

This repo is the starter for the "Strike Day at BER" ("Streiktag am BER") challenge by Deepslate GmbH. The team builds
the rebooking hotline of the fictional airline SpreeAir as a voice agent with LiveKit and Deepslate. Overview: `README.md`.

## Setup

When the team asks you to set up the project, go through these steps in order and briefly say what happened after
each step. Stop on an error and explain it instead of skipping steps.

1. **Check tools:** `uv --version`, `livekit-server --version`, `lk --version`.
   If something is missing: on macOS `brew install uv livekit livekit-cli`. On Linux, `uv` from https://docs.astral.sh/uv/
   and LiveKit from https://docs.livekit.io/home/self-hosting/local/. On Windows, work through WSL.
2. **Dependencies:** `uv sync`
3. **Credentials:** The team needs its SpreeAir team key (from the organizers) and its own account on the
   Deepslate platform (Vendor ID, Organization ID, API Key, Voice ID).
   - Ask the team to run `scripts/configure.sh` in their own terminal. The script asks for everything and writes
     `.env.local`. It is interactive; you cannot fill it in yourself.
   - Do not let anyone send keys into the chat, and never print values from `.env.local`. Only check whether they are set:
     `grep -E '^(SPREEAIR_KEY|DEEPSLATE_[A-Z_]+)=.' .env.local | cut -d= -f1`
4. **Preview model:** The starter uses `opal-v3.0-preview`. Remind the team to enable it once: on the
   Deepslate platform, **Organization → Basic Data**, card **Experiments**, click **Enable** next to the model.
5. **Check connection:** `uv run -m flugbot.check` must show `ok` twice.
6. **First test:** Ask the team to run `uv run -m flugbot.agent console --text` in their terminal and give a
   last name. For voice in the browser: `scripts/start.sh`, then open http://localhost:8000.

## Working on the agent

- `flugbot/agent.py`: instructions in `INSTRUCTIONS`, tools as methods with `@function_tool()` in the `Hotline` class.
  The system prompt follows https://docs.deepslate.eu/prompt-engineering/system-prompt and is filled in per call
  (date, live rules, situation reports). Tools check the strike rules in code before calling the API.
- The API is rate limited (`429`, wait 30 seconds): keep requests per tool low.
- `flugbot/audio/loudness.py`: levels the agent's audio in `Hotline.realtime_audio_output_node`, so the volume stays steady.
- `flugbot/spreeair.py`: small client. `get` and `post` always return `{"status", "body"}`, even on errors.
- API docs: https://spreeair-production.up.railway.app/docs
- Agent Desk with the team's data and audit log (log in with the team key):
  https://spreeair-production.up.railway.app/desk
- By the end of a call, something must actually have happened in the system. The audit log in the Desk shows what
  the agent actually did.
