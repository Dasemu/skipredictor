"""Collect archived forecast runs and measure how wrong forecasts are per lead day.

Usage:
    python -m neural.forecast_error            # archive every 00Z run still in the bucket

Forecasts go to ``forecast_archive`` (one row per station, issue date and target
day). Compared with what later happened, they give the error of a forecast 1 to
7 days ahead; training uses its size to corrupt the "future weather" inputs the
way real forecasts are wrong, instead of assuming the forecast is perfect.
The bucket keeps runs for about nine days only: run this daily.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

import numpy as np
import pandas as pd

from neural import store, weather

logger = logging.getLogger("neural.forecast_error")
MAX_LEAD = 7
LOG_SPACE = ["precip", "snowfall", "gust_max", "wind_mean"]  # errors measured on log1p values
# Used until enough forecasts are archived: day-1 error and growth per extra lead day.
DEFAULT_SIGMA = {
    "temp_max": (1.2, 0.30), "temp_min": (1.2, 0.30), "temp_mean": (0.9, 0.28), "dewpoint_mean": (1.5, 0.30),
    "precip": (0.45, 0.07), "snowfall": (0.35, 0.06), "gust_max": (0.18, 0.03), "wind_mean": (0.16, 0.03),
    "cloud_mean": (14.0, 2.5), "radiation": (14.0, 2.5),
}
MIN_SAMPLES = 500


def archived_runs() -> list[dt.datetime]:
    """Every 00Z run still kept in the bucket."""
    fs = weather._fs()
    runs = []
    for year in fs.ls(weather.IFS, detail=False):
        if not year.rsplit("/", 1)[-1].isdigit():
            continue
        for month in fs.ls(year, detail=False):
            for day in fs.ls(month, detail=False):
                if any(run.endswith("0000Z") for run in fs.ls(day, detail=False)):
                    runs.append(dt.datetime(*(int(p) for p in day.split("/")[-3:])))
    return sorted(runs)


def collect(conn) -> None:
    stations = store.read(conn, "stations").dropna(subset=["lat", "lon"])
    cells = sorted({weather.grid_cell(st.lat, st.lon) for st in stations.itertuples()})
    hsurf = weather.read_hsurf(cells)
    done = pd.read_sql_query(
        "SELECT issued, MAX(date) AS last FROM forecast_archive WHERE model = 'ifs025' GROUP BY issued", conn)
    done = dict(zip(done["issued"], done["last"]))
    for run in archived_runs():
        issued = run.date().isoformat()
        wanted = (run.date() + dt.timedelta(days=MAX_LEAD)).isoformat()
        if done.get(issued, "") >= wanted:
            continue
        steps = [run + dt.timedelta(hours=h) for h in range(0, 145, 3)] + \
                [run + dt.timedelta(hours=h) for h in range(150, 24 * (MAX_LEAD + 1) + 1, 6)]
        try:
            rows = weather._ifs_rows(run, steps, stations, cells, hsurf)
        except FileNotFoundError:
            logger.warning("Run %s is incomplete; skipped", issued)
            continue
        rows = rows.drop(columns="source")
        rows.insert(1, "issued", issued)
        rows["model"] = "ifs025"
        store.upsert(conn, "forecast_archive", rows)
        logger.info("Run %s archived: %d rows to %s", issued, len(rows), rows["date"].max())


def error_table(conn, model: str = "ifs025") -> pd.DataFrame:
    """Forecast minus truth per station, issue date and lead day (log1p space for skewed columns)."""
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    table = "weather_daily" if model == "ifs025" else "weather_hres"
    forecast = pd.read_sql_query("SELECT * FROM forecast_archive WHERE model = ?", conn, params=(model,))
    truth = pd.read_sql_query(f"SELECT * FROM {table} WHERE date < ?", conn, params=(today,))
    merged = forecast.merge(truth, on=["slug", "date"], suffixes=("", "_true"))
    out = merged[["slug", "issued"]].copy()
    out["lead"] = (pd.to_datetime(merged["date"]) - pd.to_datetime(merged["issued"])).dt.days
    for column in store.WEATHER_COLUMNS:
        fc, tr = merged[column], merged[f"{column}_true"]
        if column in LOG_SPACE:
            fc, tr = np.log1p(fc.clip(lower=0)), np.log1p(tr.clip(lower=0))
        out[column] = fc - tr
    return out[(out["lead"] >= 1) & (out["lead"] <= MAX_LEAD)]


def error_sigma(conn) -> pd.DataFrame:
    """Standard deviation of the forecast error, rows = lead day 1..7, columns = weather columns.

    Measured leads are used where there are enough samples; the rest follow the
    default growth curve, scaled to agree with what was measured.
    """
    leads = np.arange(1, MAX_LEAD + 1)
    sigma = pd.DataFrame({col: base + growth * (leads - 1) for col, (base, growth) in DEFAULT_SIGMA.items()},
                         index=leads)[store.WEATHER_COLUMNS]
    errors = error_table(conn)
    if errors.empty:
        return sigma
    counts = errors.groupby("lead").size()
    measured = errors.groupby("lead")[store.WEATHER_COLUMNS].agg(lambda x: np.sqrt(np.nanmean(np.square(x))))
    good = [lead for lead in leads if counts.get(lead, 0) >= MIN_SAMPLES]
    if not good:
        return sigma
    for column in store.WEATHER_COLUMNS:
        ratio = float(np.mean([measured.loc[lead, column] / sigma.loc[lead, column] for lead in good]))
        sigma[column] *= ratio
        for lead in good:
            sigma.loc[lead, column] = measured.loc[lead, column]
        sigma[column] = np.maximum.accumulate(sigma[column].to_numpy())  # error never shrinks with lead
    return sigma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(store.DEFAULT_DB))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    conn = store.connect(args.db)
    collect(conn)
    print(error_sigma(conn).round(2).to_string())


if __name__ == "__main__":
    main()
