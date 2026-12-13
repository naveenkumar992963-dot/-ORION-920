
import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

def get_config(name):
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.getenv(name, "")).strip()

ACCESS_TOKEN = get_config("UPSTOX_ACCESS_TOKEN")
NIFTY_INSTRUMENT_KEY = get_config("NIFTY_INSTRUMENT_KEY")
DB_PATH = get_config("ORION_DB_PATH") or "data/orion920.sqlite3"

def validate_upstox_config():
    missing = []
    if not ACCESS_TOKEN or ACCESS_TOKEN.startswith("PASTE_"):
        missing.append("UPSTOX_ACCESS_TOKEN")
    if not NIFTY_INSTRUMENT_KEY or NIFTY_INSTRUMENT_KEY.startswith("PASTE_"):
        missing.append("NIFTY_INSTRUMENT_KEY")
    if missing:
        raise RuntimeError(
            "Set these values in Streamlit Secrets: " + ", ".join(missing)
        )
        
