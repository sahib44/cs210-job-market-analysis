"""Paths and shared helpers. Override with env vars RAW_DIR, DB_PATH, FIG_DIR, OUT_DIR."""
import os, sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = Path(os.environ.get("RAW_DIR", ROOT / "data" / "raw"))
DB = Path(os.environ.get("DB_PATH", ROOT / "data" / "jobs.db"))
FIG = Path(os.environ.get("FIG_DIR", ROOT / "figures"))
OUT = Path(os.environ.get("OUT_DIR", ROOT / "outputs"))
SQL = ROOT / "sql"
SEED = 42
for p in (FIG, OUT, DB.parent):
    p.mkdir(parents=True, exist_ok=True)


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    return con
