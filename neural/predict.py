"""Forecast the next days for every station in the corpus.

Usage:
    python -m neural.predict                       # table for all stations
    python -m neural.predict --station valgrande-pajares
    python -m neural.predict --date 2026-02-10     # replay a past day
    python -m neural.predict --json out.json

The anchor day is the last day with a status report; the weather of the
following days comes from the corpus (forecast rows for the future, reanalysis
when replaying the past).
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from neural import store
from neural.dataset import HORIZON, build_samples
from neural.model import DEFAULT_MODEL, load, predict


def latest_anchor(conn) -> str:
    row = conn.execute("SELECT MAX(date) FROM status_daily WHERE reported = 1").fetchone()
    if not row or not row[0]:
        raise ValueError("The corpus has no status reports; run neural.build_corpus first.")
    return row[0]


def forecast(conn, model_path=DEFAULT_MODEL, anchor_date: str | None = None) -> pd.DataFrame:
    """One row per station and forecast day."""
    models, scaler, station_index, temperature, _ = load(model_path)
    anchor_date = anchor_date or latest_anchor(conn)
    samples, _ = build_samples(conn, station_index, anchor_date)
    prob, frac = predict(models, scaler, samples, temperature)
    names = store.read(conn, "stations").set_index("slug")
    rows = []
    for i, meta in samples.meta.iterrows():
        for h in range(HORIZON):
            day = pd.Timestamp(meta["date"]) + pd.Timedelta(days=h + 1)
            km_total = meta["km_total"]
            rows.append({
                "slug": meta["slug"],
                "name": names.loc[meta["slug"], "name"],
                "country": names.loc[meta["slug"], "country"],
                "anchor": meta["date"],
                "open_on_anchor": bool(meta["open_today"]),
                "date": day.strftime("%Y-%m-%d"),
                "p_open": round(float(prob[i, h]), 3),
                "km_open": None if pd.isna(km_total) else round(float(frac[i, h] * km_total), 1),
                "km_total": None if pd.isna(km_total) else float(km_total),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(store.DEFAULT_DB))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--date", help="anchor day (last day with a known report), YYYY-MM-DD")
    parser.add_argument("--station", help="only this station slug")
    parser.add_argument("--json", help="write the forecast to this file")
    args = parser.parse_args()
    table = forecast(store.connect(args.db), args.model, args.date)
    if args.station:
        table = table[table["slug"] == args.station]
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(table.to_dict("records"), handle, indent=1)
    prob = table.pivot(index="name", columns="date", values="p_open").mul(100).round(0).astype(int)
    km = table.pivot(index="name", columns="date", values="km_open")
    print(f"Anchor day: {table['anchor'].iloc[0]}   P(open) %")
    print(prob.to_string())
    print("\nExpected km open")
    print(km.to_string())


if __name__ == "__main__":
    main()
