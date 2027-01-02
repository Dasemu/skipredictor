"""Calendar signals that drive demand and opening decisions: holidays, long
weekends, Christmas, Easter week and the French winter break."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

COLUMNS = ["holiday", "long_weekend", "christmas", "easter_week", "winter_break", "days_to_easter"]


@lru_cache(maxsize=None)
def _national(country: str, year: int) -> frozenset:
    days = set(holidays.country_holidays(country, years=year).keys())
    # Widely observed in ski regions although not national everywhere.
    days |= {easter(year) - dt.timedelta(days=3), easter(year) + dt.timedelta(days=1)}
    return frozenset(days)


def day_features(dates: pd.DatetimeIndex, country: str) -> pd.DataFrame:
    """One row per day with the columns in ``COLUMNS``."""
    country = country if country in ("ES", "FR", "AD") else "ES"
    days = [d.date() for d in dates]
    holiday = np.array([d in _national(country, d.year) for d in days])
    off = holiday | np.asarray(dates.dayofweek >= 5)
    # A working day squeezed between two days off is a bridge.
    bridge = ~off & np.roll(off, 1) & np.roll(off, -1)
    bridge[[0, -1]] = False
    free = off | bridge
    run = pd.Series(free).groupby((pd.Series(free) != pd.Series(free).shift()).cumsum()).transform("size")
    long_weekend = free & (run.to_numpy() >= 3)
    # Easter of the ski season the day belongs to (next spring from August on).
    easter_day = np.array([easter(d.year + (d.month >= 8)) for d in days], dtype="datetime64[D]")
    offset = (easter_day - dates.to_numpy().astype("datetime64[D]")).astype(int)
    month, day = np.asarray(dates.month), np.asarray(dates.day)
    this_easter = np.array([easter(d.year) for d in days], dtype="datetime64[D]")
    week_offset = (this_easter - dates.to_numpy().astype("datetime64[D]")).astype(int)
    return pd.DataFrame({
        "holiday": holiday.astype(float),
        "long_weekend": long_weekend.astype(float),
        "christmas": (((month == 12) & (day >= 22)) | ((month == 1) & (day <= 7))).astype(float),
        "easter_week": ((week_offset <= 8) & (week_offset >= -1)).astype(float),
        # French zones stagger their winter holidays over these five weeks.
        "winter_break": (((month == 2) & (day >= 6)) | ((month == 3) & (day <= 9))).astype(float),
        "days_to_easter": np.clip(offset, -30, 150) / 30,
    }, index=dates)
