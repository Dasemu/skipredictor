"""SQLite storage for the neural corpus (stations, daily status, daily weather)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "neural" / "corpus.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
    slug TEXT PRIMARY KEY,
    infonieve_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    country TEXT,
    lat REAL,
    lon REAL,
    elev_min REAL,
    elev_max REAL,
    km_total REAL
);
CREATE TABLE IF NOT EXISTS status_daily (
    slug TEXT NOT NULL,
    date TEXT NOT NULL,
    season INTEGER NOT NULL,
    reported INTEGER NOT NULL,
    is_open INTEGER NOT NULL,
    km_open REAL,
    km_total REAL,
    depth_min REAL,
    depth_max REAL,
    status_code REAL,
    pistes_open REAL,
    pistes_total REAL,
    snow_quality TEXT,
    PRIMARY KEY (slug, date)
);
CREATE TABLE IF NOT EXISTS weather_daily (
    slug TEXT NOT NULL,
    date TEXT NOT NULL,
    temp_max REAL,
    temp_min REAL,
    temp_mean REAL,
    precip REAL,
    snowfall REAL,
    gust_max REAL,
    wind_mean REAL,
    cloud_mean REAL,
    radiation REAL,
    dewpoint_mean REAL,
    source TEXT,
    PRIMARY KEY (slug, date)
);
CREATE TABLE IF NOT EXISTS weather_hres (
    slug TEXT NOT NULL,
    date TEXT NOT NULL,
    temp_max REAL,
    temp_min REAL,
    temp_mean REAL,
    precip REAL,
    snowfall REAL,
    gust_max REAL,
    wind_mean REAL,
    cloud_mean REAL,
    radiation REAL,
    dewpoint_mean REAL,
    source TEXT,
    PRIMARY KEY (slug, date)
);
CREATE TABLE IF NOT EXISTS snow_model (
    slug TEXT NOT NULL,
    date TEXT NOT NULL,
    snow_depth REAL,
    PRIMARY KEY (slug, date)
);
CREATE TABLE IF NOT EXISTS forecast_archive (
    slug TEXT NOT NULL,
    issued TEXT NOT NULL,
    date TEXT NOT NULL,
    model TEXT NOT NULL,
    temp_max REAL,
    temp_min REAL,
    temp_mean REAL,
    precip REAL,
    snowfall REAL,
    gust_max REAL,
    wind_mean REAL,
    cloud_mean REAL,
    radiation REAL,
    dewpoint_mean REAL,
    PRIMARY KEY (slug, issued, date, model)
);
"""

WEATHER_COLUMNS = [
    "temp_max", "temp_min", "temp_mean", "precip", "snowfall",
    "gust_max", "wind_mean", "cloud_mean", "radiation", "dewpoint_mean",
]


def connect(db_path: Path | str = DEFAULT_DB) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=120)
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a corpus was first created."""
    added = {"status_daily": {"pistes_open": "REAL", "pistes_total": "REAL", "snow_quality": "TEXT"}}
    for table, columns in added.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, kind in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
    conn.commit()


def upsert(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    """Insert or replace the rows of ``df`` into ``table`` (columns must match)."""
    if df.empty:
        return
    cols = list(df.columns)
    sql = f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    rows = df.astype(object).where(pd.notna(df), None).values.tolist()
    conn.executemany(sql, rows)
    conn.commit()


def read(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM {table}", conn)
