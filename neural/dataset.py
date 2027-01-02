"""Turn the corpus into model samples.

A sample is one station on one anchor day ``t`` (the last day whose report is
known). Inputs: the previous ``PAST`` days of weather and status, the weather
of the next ``HORIZON`` days, and station/season context. Targets: open/closed
and the fraction of kilometres open on each of the next ``HORIZON`` days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from neural import store

PAST = 21
HORIZON = 7
MAX_CARRY_DAYS = 5
MIN_OPEN_DAYS = 10  # station-seasons with fewer open days are treated as not reported

WEATHER = store.WEATHER_COLUMNS
PAST_FEATURES = WEATHER + ["is_open", "km_frac", "depth", "status_known", "dow_sin", "dow_cos", "weekend"]
FUTURE_FEATURES = WEATHER + [
    "dow_sin", "dow_cos", "weekend", "doy_sin", "doy_cos",
    "hist_open_rate", "hist_km_frac", "same_dow_open", "same_dow_km",
]
CONTEXT_FEATURES = [
    "elev_min", "elev_max", "km_total_log", "lat", "lon",
    "doy_sin", "doy_cos",
    "snow_7", "snow_30", "snow_season", "pdd_7", "pdd_30", "rain_7",
    "open_frac_7", "open_frac_30", "days_since_open", "season_open_days", "season_km_max",
    "depth_last", "hist_open_rate", "hist_km_frac", "is_open", "km_frac",
]


@dataclass
class Samples:
    past: np.ndarray       # (n, PAST, len(PAST_FEATURES))
    future: np.ndarray     # (n, HORIZON, len(FUTURE_FEATURES))
    context: np.ndarray    # (n, len(CONTEXT_FEATURES))
    station: np.ndarray    # (n,) station index, 0 = unknown
    open: np.ndarray       # (n, HORIZON) 0/1, NaN when unknown
    km_frac: np.ndarray    # (n, HORIZON) 0..1, NaN when unknown
    meta: pd.DataFrame     # slug, date (anchor), season, km_total, open_today

    def __len__(self) -> int:
        return len(self.station)

    def subset(self, mask: np.ndarray) -> "Samples":
        return Samples(self.past[mask], self.future[mask], self.context[mask], self.station[mask],
                       self.open[mask], self.km_frac[mask], self.meta[mask].reset_index(drop=True))


def season_of(dates: pd.DatetimeIndex) -> np.ndarray:
    return np.where(dates.month >= 8, dates.year, dates.year - 1)


def station_frame(station: pd.Series, status: pd.DataFrame, weather: pd.DataFrame,
                  current_season: int | None = None) -> pd.DataFrame:
    """Continuous daily frame for one station with every derived column.

    ``current_season`` is exempt from the minimum-open-days filter: a season
    that has just started legitimately has few open days so far.
    """
    weather = weather.set_index(pd.to_datetime(weather["date"]))[WEATHER].sort_index()
    frame = weather.reindex(pd.date_range(weather.index.min(), weather.index.max(), freq="D"))
    frame[WEATHER] = frame[WEATHER].interpolate(limit=3).ffill().bfill()
    frame["season"] = season_of(frame.index)

    status = status.set_index(pd.to_datetime(status["date"]))
    open_days = status.groupby("season")["is_open"].sum()
    status = status[(status["season"].map(open_days) >= MIN_OPEN_DAYS) | (status["season"] == current_season)]
    km_total = status["km_total"].where(status["km_total"] > 0)
    km_total = km_total.fillna(station["km_total"] if pd.notna(station["km_total"]) else np.nan)
    km_frac = (status["km_open"] / km_total).clip(0, 1).where(status["reported"] == 1)

    frame["status_known"] = status["reported"].reindex(frame.index).fillna(0)
    known = frame["status_known"] == 1
    frame["is_open_raw"] = status["is_open"].reindex(frame.index).where(known)
    frame["km_frac_raw"] = km_frac.reindex(frame.index).where(known)
    frame.loc[frame["is_open_raw"] == 0, "km_frac_raw"] = 0.0
    frame["km_total"] = km_total.reindex(frame.index).ffill().bfill()
    # Inputs carry the last known status across short gaps (the site's history
    # lags a few days); ``status_known`` tells the model which days are real.
    frame["is_open"] = frame["is_open_raw"].ffill(limit=MAX_CARRY_DAYS).fillna(0)
    frame["km_frac"] = frame["km_frac_raw"].ffill(limit=MAX_CARRY_DAYS).fillna(0)
    depth = status["depth_max"].reindex(frame.index)
    frame["depth"] = depth.fillna(0) / 100
    frame["depth_last"] = depth.ffill(limit=7).fillna(0) / 100

    frame["dow_sin"] = np.sin(2 * np.pi * frame.index.dayofweek / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * frame.index.dayofweek / 7)
    frame["weekend"] = (frame.index.dayofweek >= 5).astype(float)
    frame["doy_sin"] = np.sin(2 * np.pi * frame.index.dayofyear / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * frame.index.dayofyear / 365.25)

    pdd = frame["temp_mean"].clip(lower=0)
    rain = (frame["precip"] - frame["snowfall"]).clip(lower=0)
    frame["snow_7"] = frame["snowfall"].rolling(7, min_periods=1).sum()
    frame["snow_30"] = frame["snowfall"].rolling(30, min_periods=1).sum()
    frame["snow_season"] = frame.groupby("season")["snowfall"].cumsum()
    frame["pdd_7"] = pdd.rolling(7, min_periods=1).sum()
    frame["pdd_30"] = pdd.rolling(30, min_periods=1).sum()
    frame["rain_7"] = rain.rolling(7, min_periods=1).sum()
    frame["open_frac_7"] = frame["is_open"].rolling(7, min_periods=1).mean()
    frame["open_frac_30"] = frame["is_open"].rolling(30, min_periods=1).mean()
    last_open = pd.Series(np.where(frame["is_open"] == 1, np.arange(len(frame)), np.nan), frame.index).ffill()
    frame["days_since_open"] = (np.arange(len(frame)) - last_open).fillna(60).clip(upper=60)
    frame["season_open_days"] = frame.groupby("season")["is_open"].cumsum()
    frame["season_km_max"] = frame.groupby("season")["km_frac"].cummax()

    # What this station usually does on this calendar day in *earlier* seasons
    # (expanding, so it never looks at the season being predicted or later ones).
    frame["hist_open_rate"], frame["hist_km_frac"] = _history_profile(frame)

    # How the station did on the same weekday over the previous four weeks
    # (weekend-only stations). Uses days at least a week old, so for horizons
    # up to 7 days it never looks past the anchor day.
    assert HORIZON <= 7
    for column, source in (("same_dow_open", "is_open"), ("same_dow_km", "km_frac")):
        frame[column] = sum(frame[source].shift(7 * k) for k in range(1, 5)).div(4).fillna(0)

    frame["elev_min"] = station["elev_min"] if pd.notna(station["elev_min"]) else np.nan
    frame["elev_max"] = station["elev_max"] if pd.notna(station["elev_max"]) else np.nan
    frame["km_total_log"] = np.log1p(frame["km_total"].fillna(0))
    frame["lat"], frame["lon"] = station["lat"], station["lon"]
    return frame


def _history_profile(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Mean open rate / km fraction for the same week of the year over past seasons."""
    week = np.minimum(frame.index.dayofyear // 7, 51)
    known = frame[frame["status_known"] == 1]
    table = known.groupby([known["season"], week[frame["status_known"] == 1]])[["is_open", "km_frac"]].mean()
    table.index.names = ["season", "week"]
    seasons = sorted(frame["season"].unique())
    rate = pd.Series(np.nan, frame.index)
    kmf = pd.Series(np.nan, frame.index)
    for season in seasons:
        earlier = table[table.index.get_level_values("season") < season]
        if earlier.empty:
            continue
        profile = earlier.groupby("week").mean()
        mask = frame["season"] == season
        weeks = pd.Series(week[mask], frame.index[mask])
        rate[mask] = weeks.map(profile["is_open"])
        kmf[mask] = weeks.map(profile["km_frac"])
    return rate, kmf


def _windows(frame: pd.DataFrame, anchors: np.ndarray):
    past_values = frame[PAST_FEATURES].to_numpy("float32")
    future_values = frame[FUTURE_FEATURES].to_numpy("float32")
    offsets_past = np.arange(-PAST + 1, 1)
    offsets_future = np.arange(1, HORIZON + 1)
    past = past_values[anchors[:, None] + offsets_past]
    future_index = np.minimum(anchors[:, None] + offsets_future, len(frame) - 1)
    future = future_values[future_index]
    return past, future, future_index


def build_samples(conn, station_index: dict[str, int] | None = None,
                  anchor_date: str | None = None) -> tuple[Samples, dict[str, int]]:
    """Build samples for training (all anchors with a known target) or, with
    ``anchor_date``, one inference sample per station anchored on that day."""
    stations = store.read(conn, "stations").dropna(subset=["lat", "lon"])
    status = store.read(conn, "status_daily")
    weather = pd.read_sql_query("SELECT * FROM weather_daily", conn)
    current_season = int(status["season"].max()) if len(status) else None
    if station_index is None:
        station_index = {slug: i + 1 for i, slug in enumerate(sorted(stations["slug"]))}

    parts = []
    for _, station in stations.iterrows():
        slug = station["slug"]
        st_weather = weather[weather["slug"] == slug]
        st_status = status[status["slug"] == slug]
        if st_weather.empty or (st_status.empty and anchor_date is None):
            continue
        frame = station_frame(station, st_status, st_weather, current_season)
        n = len(frame)
        if anchor_date is not None:
            position = frame.index.get_indexer([pd.Timestamp(anchor_date)])[0]
            if position < PAST or position + HORIZON >= n:
                continue
            anchors = np.array([position])
        else:
            target_known = frame["status_known"].to_numpy() == 1
            anchors = np.arange(PAST, n - HORIZON)
            has_target = np.array([target_known[a + 1:a + 1 + HORIZON].any() for a in anchors])
            anchors = anchors[has_target]
        if len(anchors) == 0:
            continue
        past, future, future_index = _windows(frame, anchors)
        is_open = frame["is_open_raw"].to_numpy("float32")[future_index]
        km_frac = frame["km_frac_raw"].to_numpy("float32")[future_index]
        meta = pd.DataFrame({
            "slug": slug,
            "date": frame.index[anchors].strftime("%Y-%m-%d"),
            "season": frame["season"].to_numpy()[anchors],
            "km_total": frame["km_total"].to_numpy()[anchors],
            "open_today": frame["is_open"].to_numpy()[anchors],
            "km_frac_today": frame["km_frac"].to_numpy()[anchors],
        })
        parts.append((past, future, frame[CONTEXT_FEATURES].to_numpy("float32")[anchors],
                      np.full(len(anchors), station_index.get(slug, 0)), is_open, km_frac, meta))

    if not parts:
        raise ValueError("No samples could be built: is the corpus empty?")
    stack = lambda i: np.concatenate([p[i] for p in parts])  # noqa: E731
    samples = Samples(stack(0), stack(1), stack(2), stack(3).astype("int64"), stack(4), stack(5),
                      pd.concat([p[6] for p in parts], ignore_index=True))
    return samples, station_index
