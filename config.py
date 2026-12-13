import os
from dotenv import load_dotenv

load_dotenv()
ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
NIFTY_INSTRUMENT_KEY = os.getenv("NIFTY_INSTRUMENT_KEY", "").strip()
DB_PATH = os.getenv("ORION_DB_PATH", "data/orion920.sqlite3")


def validate_upstox_config() -> None:
    missing = []
    if not ACCESS_TOKEN or ACCESS_TOKEN.startswith("PASTE_"):
        missing.append("UPSTOX_ACCESS_TOKEN")
    if not NIFTY_INSTRUMENT_KEY or NIFTY_INSTRUMENT_KEY.startswith("PASTE_"):
        missing.append("NIFTY_INSTRUMENT_KEY")
    if missing:
        raise RuntimeError("Set these values in your local .env file: " + ", ".join(missing))
