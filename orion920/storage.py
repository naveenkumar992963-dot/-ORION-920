from pathlib import Path
import sqlite3
import pandas as pd
from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
 instrument_key TEXT NOT NULL, timestamp TEXT NOT NULL, interval TEXT NOT NULL,
 open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
 volume REAL, open_interest REAL, source TEXT NOT NULL,
 PRIMARY KEY(instrument_key,timestamp,interval)
);
CREATE TABLE IF NOT EXISTS option_quotes (
 instrument_key TEXT NOT NULL, timestamp TEXT NOT NULL, underlying_key TEXT,
 expiry TEXT, strike REAL, option_type TEXT, ltp REAL, bid REAL, ask REAL,
 volume REAL, open_interest REAL, iv REAL, delta REAL, gamma REAL, theta REAL, vega REAL,
 source TEXT NOT NULL, PRIMARY KEY(instrument_key,timestamp)
);
CREATE TABLE IF NOT EXISTS collection_runs (
 id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL,
 finished_at TEXT, instrument_key TEXT NOT NULL, date_from TEXT NOT NULL,
 date_to TEXT NOT NULL, rows_received INTEGER DEFAULT 0,
 status TEXT NOT NULL, details TEXT
);
"""

def connect():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with connect() as con:
        con.executescript(SCHEMA)

def save_candles(df: pd.DataFrame, instrument_key: str, interval: str, source: str) -> int:
    if df.empty: return 0
    rows=[]
    for r in df.itertuples(index=False):
        ts=pd.Timestamp(r.timestamp)
        rows.append((instrument_key, ts.isoformat(), interval, float(r.open), float(r.high),
                     float(r.low), float(r.close), None if pd.isna(r.volume) else float(r.volume),
                     None if pd.isna(r.open_interest) else float(r.open_interest), source))
    with connect() as con:
        con.executemany("""INSERT INTO candles VALUES(?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(instrument_key,timestamp,interval) DO UPDATE SET
        open=excluded.open,high=excluded.high,low=excluded.low,close=excluded.close,
        volume=excluded.volume,open_interest=excluded.open_interest,source=excluded.source""", rows)
    return len(rows)

def load_candles(limit=2000, instrument_key=None, interval=None):
    """Load the newest rows, then return them in chronological order."""
    clauses = []
    params = []
    if instrument_key:
        clauses.append("instrument_key = ?")
        params.append(instrument_key)
    if interval:
        clauses.append("interval = ?")
        params.append(interval)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    query = (
        "SELECT * FROM candles" + where
        + " ORDER BY timestamp DESC LIMIT ?"
    )
    with connect() as con:
        frame = pd.read_sql_query(query, con, params=tuple(params))
    if not frame.empty:
        frame = frame.sort_values("timestamp").reset_index(drop=True)
    return frame
