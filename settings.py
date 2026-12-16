"""The one place settings come from: .env.local next to this file.

Every key, URL and tuning value is read from .env.local only. It overrides anything set in the shell, so a stale
exported variable can never win. No other .env file is read. Run ./configure.sh to create .env.local.
"""

from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent / ".env.local"


def load_settings() -> None:
    if not ENV_FILE.is_file():
        raise SystemExit(f"{ENV_FILE.name} is missing. Run ./configure.sh to create it.")
    load_dotenv(ENV_FILE, override=True)


load_settings()
