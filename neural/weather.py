"""Daily weather per station from Open-Meteo's public S3 archive (no API key).

Two sources, same 0.25 degree grid and units:
- ERA5 reanalysis (hourly, 2009 to about a week ago): the training history.
- ECMWF IFS forecast runs (3-hourly, 15 days ahead): the days after ERA5 ends
  and the forecast horizon. These rows are replaced on every update.

Temperatures are shifted from the grid-cell altitude to the station's mean
altitude with a standard lapse rate, which matters a lot in the mountains.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from neural import store

logger = logging.getLogger(__name__)

BUCKET = "openmeteo"
ERA5 = f"{BUCKET}/data/copernicus_era5"
IFS = f"{BUCKET}/data_spatial/ecmwf_ifs025"
HRES = f"{BUCKET}/data/ecmwf_ifs"          # 9 km, hourly, 2017 onwards, includes ~5 forecast days
ERA5_LAND = f"{BUCKET}/data/copernicus_era5_land"  # 0.1 degree, modelled snow depth
HRES_FIRST_DATE = dt.date(2017, 1, 1)
ERA5_CHUNK_HOURS = 504
FIRST_DATE = dt.date(2009, 8, 1)
GRID = 0.25
LAPSE_RATE = 0.0065  # degrees C per metre
WORKERS = 12
IFS_WORKERS = 24
FORECAST_DAYS = 9  # the model needs 7; reading each forecast step is slow

ERA5_VARS = [
    "temperature_2m", "precipitation", "snowfall_water_equivalent", "wind_gusts_10m",
    "wind_u_component_10m", "wind_v_component_10m", "cloud_cover", "shortwave_radiation",
    "dew_point_2m",
]
IFS_VARS = [
    "temperature_2m", "temperature_2m_max", "temperature_2m_min", "precipitation",
    "snowfall_water_equivalent", "wind_gusts_10m", "wind_u_component_10m",
    "wind_v_component_10m", "cloud_cover", "shortwave_radiation", "relative_humidity_2m",
]

_local = threading.local()


def _fs():
    import s3fs
    if not hasattr(_local, "fs"):
        _local.fs = s3fs.S3FileSystem(anon=True)
    return _local.fs


def _open(path: str):
    import omfiles
    return omfiles.OmFileReader.from_fsspec(_fs(), path)


def grid_cell(lat: float, lon: float) -> tuple[int, int]:
    """Nearest 0.25 degree cell as (row, column) in the global grid."""
    return int(round((lat + 90) / GRID)), int(round((lon + 180) / GRID))


def gaussian_cell(lat: float, lon: float) -> tuple[int, int]:
    """Nearest point of ECMWF's O1280 reduced Gaussian grid (about 9 km) as (0, index).

    Rows run north to south; row ``y`` of the northern half has ``20 + 4y`` points,
    and the flat index counts points row by row.
    """
    lines = 1280
    dy = 180 / (2 * lines + 0.5)
    y = int(round(lines - 1 - (lat - dy / 2) / dy))
    north = y < lines
    nx = 20 + y * 4 if north else (2 * lines - y - 1) * 4 + 20
    before = 2 * y * y + 18 * y if north else \
        4 * lines * (lines + 9) - (2 * (2 * lines - y) ** 2 + 18 * (2 * lines - y))
    x = int(round(lon / (360 / nx)))
    return 0, before + (x + nx) % nx


def land_cell(lat: float, lon: float) -> tuple[int, int]:
    """Nearest cell of the 0.1 degree ERA5-Land grid."""
    return int(round((lat + 90) / 0.1)), int(round((lon + 180) / 0.1))


def era5_files(names: list[str], start: dt.date, end: dt.date) -> list[tuple[str, dt.datetime]]:
    """Files of one variable covering [start, end], with the UTC time of their first sample.

    ``names`` is the directory listing: whole-year files cover the older years and
    504-hour chunk files the time after the last year file (which differs per variable).
    """
    epoch = dt.datetime(1970, 1, 1)
    years = sorted(int(m.group(1)) for n in names if (m := re.fullmatch(r"year_(\d{4})\.om", n)))
    chunks = sorted(int(m.group(1)) for n in names if (m := re.fullmatch(r"chunk_(\d+)\.om", n)))
    files = [(f"year_{y}.om", dt.datetime(y, 1, 1)) for y in years if start.year <= y <= end.year]
    after_years = dt.datetime(years[-1] + 1, 1, 1) if years else epoch
    lo = max(dt.datetime.combine(start, dt.time()), after_years)
    hi = dt.datetime.combine(end, dt.time(23))
    for chunk in chunks:
        t0 = epoch + dt.timedelta(hours=chunk * ERA5_CHUNK_HOURS)
        if t0 <= hi and t0 + dt.timedelta(hours=ERA5_CHUNK_HOURS) > lo:
            files.append((f"chunk_{chunk}.om", t0))
    return files


def _read_era5_file(var: str, suffix: str, t0: dt.datetime, cells: list[tuple[int, int]],
                    root: str = ERA5) -> pd.DataFrame:
    reader = _open(f"{root}/{var}/{suffix}")
    times = pd.date_range(t0, periods=reader.shape[2], freq="h")
    out = {}
    for cell in cells:
        out[cell] = np.asarray(reader[cell[0], cell[1], :], dtype="float32")
    frame = pd.DataFrame(out, index=times)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def fetch_era5_hourly(cells: list[tuple[int, int]], start: dt.date, end: dt.date,
                      root: str = ERA5, variables: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Hourly series per variable, columns = grid cells, NaN where not yet published.

    Works for every time-series dataset of the bucket (ERA5, ERA5-Land, IFS 9 km):
    they share the year/chunk file layout and are indexed as ``[a, b, time]``.
    """
    variables = variables or ERA5_VARS
    jobs = []
    for var in variables:
        names = [path.rsplit("/", 1)[-1] for path in _fs().ls(f"{root}/{var}", detail=False)]
        jobs += [(var, suffix, t0) for suffix, t0 in era5_files(names, start, end)]
    with ThreadPoolExecutor(WORKERS) as pool:
        frames = list(pool.map(lambda job: _read_era5_file(*job, cells, root), jobs))
    hourly = {}
    for var in variables:
        parts = [f for (v, _, _), f in zip(jobs, frames) if v == var and not f.empty]
        series = pd.concat(parts).sort_index()
        series = series[~series.index.duplicated(keep="last")]
        hourly[var] = series.loc[str(start):str(end)]
    return hourly


def daily_from_hourly(hourly: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Aggregate hourly (or 3-hourly) variables to the daily columns we store."""
    day = lambda frame: frame.index.floor("D")  # noqa: E731
    temp = hourly["temperature_2m"]
    wind = np.hypot(hourly["wind_u_component_10m"], hourly["wind_v_component_10m"])
    t_max = hourly.get("temperature_2m_max", temp)
    t_min = hourly.get("temperature_2m_min", temp)
    daily = {
        "temp_max": t_max.groupby(day(t_max)).max(),
        "temp_min": t_min.groupby(day(t_min)).min(),
        "temp_mean": temp.groupby(day(temp)).mean(),
        "precip": hourly["precipitation"].groupby(day(hourly["precipitation"])).sum(min_count=1),
        "snowfall": hourly["snowfall_water_equivalent"].groupby(
            day(hourly["snowfall_water_equivalent"])).sum(min_count=1),
        "gust_max": hourly["wind_gusts_10m"].groupby(day(hourly["wind_gusts_10m"])).max(),
        "wind_mean": wind.groupby(day(wind)).mean(),
        "cloud_mean": hourly["cloud_cover"].groupby(day(hourly["cloud_cover"])).mean(),
        "radiation": hourly["shortwave_radiation"].groupby(day(hourly["shortwave_radiation"])).mean(),
    }
    if "dew_point_2m" in hourly:
        dew = hourly["dew_point_2m"]
    else:  # Magnus formula from relative humidity
        rh = hourly["relative_humidity_2m"].clip(lower=1) / 100
        gamma = np.log(rh) + 17.625 * temp / (243.04 + temp)
        dew = 243.04 * gamma / (17.625 - gamma)
    daily["dewpoint_mean"] = dew.groupby(day(dew)).mean()
    return daily


def station_rows(daily: dict[str, pd.DataFrame], stations: pd.DataFrame, hsurf: dict, source: str,
                 complete: pd.Series, locate=None) -> pd.DataFrame:
    """One row per station and complete day, with lapse-rate corrected temperatures."""
    locate = locate or grid_cell
    rows = []
    days = complete.index[complete]
    for st in stations.itertuples():
        cell = locate(st.lat, st.lon)
        frame = pd.DataFrame({col: values[cell] for col, values in daily.items()}).reindex(days)
        elevations = [e for e in (st.elev_min, st.elev_max) if pd.notna(e)]
        if elevations:
            shift = LAPSE_RATE * (hsurf[cell] - float(np.mean(elevations)))
            for col in ("temp_max", "temp_min", "temp_mean", "dewpoint_mean"):
                frame[col] += shift
        frame.insert(0, "date", frame.index.strftime("%Y-%m-%d"))
        frame.insert(0, "slug", st.slug)
        frame["source"] = source
        rows.append(frame.dropna(subset=["temp_mean"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def read_hsurf(cells: list[tuple[int, int]], root: str = ERA5) -> dict:
    reader = _open(f"{root}/static/HSURF.om")
    return {cell: float(np.asarray(reader[cell[0]:cell[0] + 1, cell[1]:cell[1] + 1]).ravel()[0]) for cell in cells}


def _read_ifs_step(path: str, box: tuple[int, int, int, int]) -> dict[str, np.ndarray]:
    reader = _open(path)
    names = {reader.get_child_by_index(i).name for i in range(reader.num_children)}
    y0, y1, x0, x1 = box
    return {var: np.asarray(reader.get_child_by_name(var)[y0:y1, x0:x1], dtype="float32")
            for var in IFS_VARS if var in names}


def fetch_ifs_run(reference: dt.datetime, valid_times: list[dt.datetime],
                  cells: list[tuple[int, int]]) -> dict[str, pd.DataFrame]:
    """3-hourly series per variable for one forecast run."""
    ys, xs = [c[0] for c in cells], [c[1] for c in cells]
    box = (min(ys), max(ys) + 1, min(xs), max(xs) + 1)
    run_dir = f"{IFS}/{reference:%Y/%m/%d/%H%M}Z"
    paths = [f"{run_dir}/{t:%Y-%m-%dT%H%M}.om" for t in valid_times]
    with ThreadPoolExecutor(IFS_WORKERS) as pool:
        steps = list(pool.map(lambda p: _read_ifs_step(p, box), paths))
    series = {}
    for var in IFS_VARS:
        data = {cell: [step[var][cell[0] - box[0], cell[1] - box[2]] if var in step else np.nan
                       for step in steps] for cell in cells}
        frame = pd.DataFrame(data, index=pd.DatetimeIndex(valid_times))
        frame.columns = pd.MultiIndex.from_tuples(frame.columns)
        series[var] = frame
    return series


def _complete_days(index: pd.DatetimeIndex, values: pd.DataFrame, samples_per_day: int) -> pd.Series:
    valid = values.notna().all(axis=1)
    return valid.groupby(index.floor("D")).sum() >= samples_per_day


def ifs_daily(stations: pd.DataFrame, cells, hsurf, first_day: dt.date) -> pd.DataFrame:
    """Forecast rows from ``first_day`` on: older runs fill past days, the latest run the future."""
    with _fs().open(f"{IFS}/latest.json") as handle:
        latest = json.load(handle)
    reference = dt.datetime.fromisoformat(latest["reference_time"].replace("Z", "")).replace(tzinfo=None)
    valid = [dt.datetime.strptime(t, "%Y-%m-%dT%H:%MZ") for t in latest["valid_times"]]
    valid = [t for t in valid if t <= reference + dt.timedelta(days=FORECAST_DAYS)]
    frames = []
    day = first_day
    while day < reference.date():  # analysis-like first 24 h of each past 00Z run
        run = dt.datetime.combine(day, dt.time())
        times = [run + dt.timedelta(hours=h) for h in range(0, 25, 3)]
        try:
            frames.append(_ifs_rows(run, times, stations, cells, hsurf).query("date == @day.isoformat()"))
        except FileNotFoundError:
            logger.warning("IFS run %s no longer archived; day left empty", run)
        day += dt.timedelta(days=1)
    frames.append(_ifs_rows(reference, valid, stations, cells, hsurf)
                  .query("date >= @reference.date().isoformat()"))
    return pd.concat(frames, ignore_index=True)


def _ifs_rows(reference, times, stations, cells, hsurf) -> pd.DataFrame:
    series = fetch_ifs_run(reference, times, cells)
    # Accumulated fields valid at time t describe the period ending at t (3 h long at
    # first, 6 h later in the run): moving them back one hour files them under the
    # day that period belongs to, whatever its length.
    for var in ("precipitation", "snowfall_water_equivalent", "shortwave_radiation",
                "wind_gusts_10m", "temperature_2m_max", "temperature_2m_min"):
        series[var] = series[var].set_axis(series[var].index - pd.Timedelta(hours=1))
    daily = daily_from_hourly(series)
    temp = series["temperature_2m"]
    complete = _complete_days(temp.index, temp, 4)
    return station_rows(daily, stations, hsurf, "ifs", complete)


def _last_dates(conn, table: str, where: str, slugs) -> list:
    done = pd.read_sql_query(f"SELECT slug, MAX(date) AS last FROM {table} WHERE {where} GROUP BY slug", conn)
    have = dict(zip(done["slug"], done["last"]))
    return [have.get(slug) for slug in slugs]


def update_hres(conn, stations: pd.DataFrame, today: dt.date) -> None:
    """IFS 9 km: past days are analysis-like, days from today on are the forecast."""
    cells = sorted({gaussian_cell(st.lat, st.lon) for st in stations.itertuples()})
    lasts = _last_dates(conn, "weather_hres", "source='analysis'", stations["slug"])
    start = HRES_FIRST_DATE if any(v is None for v in lasts) else \
        dt.date.fromisoformat(min(lasts)) - dt.timedelta(days=1)
    logger.info("IFS 9 km %s -> forecast end for %d points", start, len(cells))
    hourly = fetch_era5_hourly(cells, start, today + dt.timedelta(days=FORECAST_DAYS), HRES)
    complete = _complete_days(hourly["temperature_2m"].index, hourly["temperature_2m"], 24)
    rows = station_rows(daily_from_hourly(hourly), stations, read_hsurf(cells, HRES), "analysis",
                        complete, gaussian_cell)
    rows.loc[rows["date"] >= today.isoformat(), "source"] = "forecast"
    conn.execute("DELETE FROM weather_hres WHERE source='forecast'")
    store.upsert(conn, "weather_hres", rows)
    logger.info("IFS 9 km: %d rows stored, forecast to %s", len(rows), rows["date"].max())


def update_snow_model(conn, stations: pd.DataFrame, today: dt.date) -> None:
    """ERA5-Land modelled snow depth (metres) at the nearest 0.1 degree cell."""
    cells = sorted({land_cell(st.lat, st.lon) for st in stations.itertuples()})
    lasts = _last_dates(conn, "snow_model", "1=1", stations["slug"])
    start = FIRST_DATE if any(v is None for v in lasts) else \
        dt.date.fromisoformat(min(lasts)) + dt.timedelta(days=1)
    if start > today:
        return
    depth = fetch_era5_hourly(cells, start, today, ERA5_LAND, ["snow_depth"])["snow_depth"]
    daily = depth.groupby(depth.index.floor("D")).mean()
    complete = _complete_days(depth.index, depth, 24)
    days = complete.index[complete]
    rows = [pd.DataFrame({"slug": st.slug, "date": days.strftime("%Y-%m-%d"),
                          "snow_depth": daily[land_cell(st.lat, st.lon)].reindex(days).to_numpy()})
            for st in stations.itertuples()]
    rows = pd.concat(rows, ignore_index=True).dropna()
    store.upsert(conn, "snow_model", rows)
    logger.info("ERA5-Land snow depth: %d rows stored", len(rows))


def archive_forecasts(conn, today: dt.date) -> None:
    """Keep today's forecasts for good, so models can later be trained and scored on
    real forecast error instead of reanalysis."""
    columns = ", ".join(store.WEATHER_COLUMNS)
    for model, table, where in (("ifs025", "weather_daily", "source='ifs'"),
                                ("ifs9", "weather_hres", "source='forecast'")):
        conn.execute(
            f"INSERT OR REPLACE INTO forecast_archive (slug, issued, date, model, {columns}) "
            f"SELECT slug, ?, date, ?, {columns} FROM {table} WHERE {where} AND date >= ?",
            (today.isoformat(), model, today.isoformat()))
    conn.commit()


def update_weather(conn, today: dt.date | None = None) -> None:
    """Bring every weather table up to date and archive today's forecasts."""
    stations = store.read(conn, "stations").dropna(subset=["lat", "lon"])
    cells = sorted({grid_cell(st.lat, st.lon) for st in stations.itertuples()})
    hsurf = read_hsurf(cells)
    today = today or dt.datetime.now(dt.timezone.utc).date()

    lasts = _last_dates(conn, "weather_daily", "source='era5'", stations["slug"])
    start = FIRST_DATE if any(v is None for v in lasts) else \
        dt.date.fromisoformat(min(lasts)) + dt.timedelta(days=1)
    era5_end = start - dt.timedelta(days=1)
    if start <= today:
        logger.info("ERA5 %s -> %s for %d cells", start, today, len(cells))
        hourly = fetch_era5_hourly(cells, start, today)
        complete = _complete_days(hourly["temperature_2m"].index, hourly["temperature_2m"], 24)
        rows = station_rows(daily_from_hourly(hourly), stations, hsurf, "era5", complete)
        store.upsert(conn, "weather_daily", rows)
        logger.info("ERA5: %d rows stored", len(rows))
        if len(rows):
            era5_end = dt.date.fromisoformat(rows["date"].max())

    update_snow_model(conn, stations, today)
    update_hres(conn, stations, today)

    rows = ifs_daily(stations, cells, hsurf, era5_end + dt.timedelta(days=1))
    conn.execute("DELETE FROM weather_daily WHERE source='ifs'")
    store.upsert(conn, "weather_daily", rows)
    logger.info("IFS: %d forecast rows stored (%s -> %s)", len(rows), rows["date"].min(), rows["date"].max())
    archive_forecasts(conn, today)
