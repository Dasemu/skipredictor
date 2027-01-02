"""Build or refresh the corpus: station catalog, daily status and daily weather.

Usage:
    python -m neural.build_corpus catalog          # discover stations
    python -m neural.build_corpus status [--all]   # daily reports (default: current season only)
    python -m neural.build_corpus weather          # ERA5 / IFS daily weather, incremental
    python -m neural.build_corpus all              # everything, full history
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

import pandas as pd
import requests

from neural import infonieve, store

logger = logging.getLogger("neural.build_corpus")


def current_season(today: dt.date | None = None) -> int:
    """Season is named by its starting year; it rolls over in August."""
    today = today or dt.date.today()
    return today.year if today.month >= 8 else today.year - 1


def build_catalog(conn) -> None:
    catalog = infonieve.fetch_catalog()
    catalog["km_total"] = None
    cols = ["slug", "infonieve_id", "name", "country", "lat", "lon", "elev_min", "elev_max", "km_total"]
    store.upsert(conn, "stations", catalog[cols])
    logger.info("Catalog: %d stations", len(catalog))


def build_status(conn, full: bool) -> None:
    stations = store.read(conn, "stations")
    last = current_season()
    seasons = range(infonieve.FIRST_SEASON, last + 1) if full else range(last, last + 1)
    session = requests.Session()
    for i, st in enumerate(stations.itertuples(), 1):
        frame = infonieve.fetch_history(int(st.infonieve_id), st.slug, seasons, session)
        if not frame.empty:
            # Unreported days are not stored, so they never overwrite a live report.
            store.upsert(conn, "status_daily", frame[frame["reported"] == 1])
            km_total = pd.to_numeric(frame["km_total"], errors="coerce").dropna()
            if len(km_total):
                conn.execute("UPDATE stations SET km_total=? WHERE slug=?",
                             (float(km_total.iloc[-1]), st.slug))
                conn.commit()
        live = infonieve.fetch_live_status(st.slug, session)
        if live is not None:
            store.upsert(conn, "status_daily", pd.DataFrame([live]))
        logger.info("[%d/%d] %s: %d rows, live: %s", i, len(stations), st.slug, len(frame),
                    f"{live['date']} open={live['is_open']} km={live['km_open']}" if live else "none")


def build_weather(conn) -> None:
    from neural import weather  # imported lazily: needs omfiles/s3fs
    weather.update_weather(conn)
    from neural import forecast_error
    forecast_error.collect(conn)  # keep every forecast run before the bucket drops it


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["catalog", "status", "weather", "all"])
    parser.add_argument("--all", action="store_true", help="status: download every season, not just the current one")
    parser.add_argument("--db", default=str(store.DEFAULT_DB))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conn = store.connect(args.db)
    if args.step in ("catalog", "all"):
        build_catalog(conn)
    if args.step in ("status", "all"):
        build_status(conn, full=args.all or args.step == "all")
    if args.step in ("weather", "all"):
        build_weather(conn)


if __name__ == "__main__":
    main()
