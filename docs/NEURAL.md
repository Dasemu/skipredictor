# Neural forecaster (`neural/`)

A single neural network (SkiNet) that forecasts, for every station listed on
Infonieve for Spain, Andorra and the French Pyrenees, whether it will open and
how many kilometres it will have open on each of the next 7 days.

It is self-contained: it does not use the rules engine, the legacy ML models,
the API or the bot, and has its own SQLite corpus.

## Quick start

```bash
pip install -r requirements.txt
python -m neural.build_corpus all      # ~45 min the first time: catalog, history, weather
python -m neural.train                 # ~25 min on 4 CPU cores: evaluation + final model
python -m neural.predict               # forecast table for every station
python -m neural.report                # neural/artifacts/report.html (forecast, reliability, backtest)
```

Daily refresh (incremental, ~15 min, almost all of it reading forecast files):

```bash
python -m neural.build_corpus status   # current season + today's live report
python -m neural.build_corpus weather  # new reanalysis days, latest forecast, forecast archive
python -m neural.predict
```

Run `status` every day: the history endpoint lags about four days, so the
live report is the only source for the most recent days.

Replay a past day to try the model against what happened:

```bash
python -m neural.predict --date 2026-02-10 --station valgrande-pajares
```

The shipped model is fitted on every season, so a replay of a past day is not an
independent test; the held-out scores below and the report's backtest are.

## Data

| What | Source | Notes |
|---|---|---|
| Station catalog | Infonieve country listings | Discovered, never hardcoded: id, coordinates, altitudes, km |
| Daily status | Infonieve history TSV, seasons 2009-10 onwards | Open/closed, km open, snow depth |
| Today's status | Infonieve station page | Fills the lag of the history endpoint |
| Weather history | ERA5 reanalysis, Open-Meteo public S3 bucket | Hourly, aggregated to days, 0.25° grid |
| Weather forecast | ECMWF IFS runs, same bucket | 3/6-hourly, 9 days, replaced on every update |
| Finer weather | ECMWF IFS 9 km, same bucket, from 2017 | History and forecast in one series; masked before 2017 |
| Modelled snow depth | ERA5-Land (9 km), same bucket | Published a week late, so used with a 7-day lag |
| Forecast archive | Every 00Z IFS run still in the bucket | Kept for good in `forecast_archive`; the bucket drops runs after ~9 days |
| Report details | Infonieve history TSV | Pistes open/total, minimum depth, snow quality |
| Calendar | `holidays` package + Easter | National holidays, bridges, Christmas, Easter week, French winter break |

The weather comes from the `openmeteo` S3 bucket (read anonymously with
`omfiles` + `s3fs`), not from the Open-Meteo HTTP API: no key, no daily request
limit, and history and forecast share grid and units. Temperatures are moved
from the grid-cell altitude to the station's mean altitude with a standard
lapse rate (6.5 °C/km).

Everything is stored in `data/neural/corpus.db` (tables `stations`,
`status_daily`, `weather_daily`, `weather_hres`, `snow_model`,
`forecast_archive`). It is not versioned; rebuild it per machine.

### Label rules

- Open: the report has open kilometres (or the open status).
- Closed: an explicit closed status, or no report outside the operating season.
- Unknown: up to 3 days without a report between two open days. These are
  reporting gaps, not closures, and are excluded from training and scoring.
- Station-seasons with fewer than 10 open days are dropped as "not reported".

Stations that are combined domains without coordinates on Infonieve (for
example the joint Astún–Candanchú entry) have no weather and are skipped.

## Model

One sample is a station on an anchor day `t`, the last day with a known report.

- Past: 21 days of weather (25 km and 9 km), status, km and piste fraction,
  snow depth (min and max), reported snow quality, weekday and holidays.
- Future: 7 days of forecast weather (25 km and 9 km), weekday, holidays and
  school breaks, what the station did on that weekday in the last four weeks,
  and its usual behaviour that week of the year in earlier seasons.
- Context: altitudes, size, location, season-to-date snowfall and melt
  (positive degree-days), modelled snow depth and its trend, recent open rate,
  days to Easter, and a learned station embedding.

A GRU encodes the past, a second GRU rolls over the forecast days, and two
heads output the open probability and the fraction of kilometres open. Outputs
are expressed as a correction to "tomorrow looks like today". The shipped model
is an ensemble of 4 networks with per-horizon temperature scaling.

Two training choices matter for how the model behaves live:

- **Forecast error.** The future weather is corrupted on every epoch with an
  error that grows with lead time and persists from day to day (about 1 °C at
  day+1, 2.6 °C at day+7), so the model learns how far to trust a forecast.
  `python -m neural.forecast_error` archives real forecast runs and measures
  that error; once there are at least 500 station-days per lead it replaces the
  default curve. A week of archive agrees with the defaults so far.
- **Status changes.** Days whose status differs from today's weigh 1.5x in the
  loss. In the experiments this raised accuracy on the days that change (from
  34 % to 39 % at day+1, 51 % to 61 % at day+7) with no measurable loss of
  overall accuracy; a weight of 2x caught more changes still but cost 0.4 points.

Embedding index 0 is an "unknown station": 5 % of training samples use it, so a
station added to the catalog gets a sensible forecast before retraining.

## Evaluation

Split by season, never by day: train on the oldest seasons, early-stop and
calibrate on the next two, test on the last three. `python -m neural.train`
writes the scores to `neural/artifacts/metrics.json` next to two references on
the same test set:

- persistence: every future day repeats today's status and kilometres;
- LightGBM: gradient boosting on the same inputs, one model per horizon.

Results on the held-out seasons 2024-2026 (25,458 forecasts, 63 stations;
trained on 2009-2021, validated on 2022-2023), **with forecast-like error added
to the future weather** (`with_forecast_error` in `metrics.json`; the scores
with perfect weather are there too and are 0.0-0.2 points higher):

| Horizon | SkiNet acc. | LightGBM acc. | Blend acc. | Persistence acc. | SkiNet acc. on status changes | LightGBM acc. on status changes | SkiNet km MAE | LightGBM km MAE | Persistence km MAE |
|---|---|---|---|---|---|---|---|---|---|
| day+1 | 96.0 % | 96.4 % | 96.4 % | 95.0 % | 39 % | 40 % | 1.81 | 2.17 | 2.11 |
| day+2 | 94.5 % | 94.8 % | 95.0 % | 92.4 % | 51 % | 43 % | 2.21 | 2.69 | 2.74 |
| day+3 | 93.8 % | 93.8 % | 94.2 % | 90.8 % | 56 % | 46 % | 2.52 | 3.12 | 3.25 |
| day+4 | 93.3 % | 92.9 % | 93.6 % | 89.3 % | 59 % | 48 % | 2.76 | 3.43 | 3.71 |
| day+5 | 92.9 % | 92.1 % | 93.1 % | 88.0 % | 61 % | 49 % | 2.98 | 3.69 | 4.08 |
| day+6 | 92.3 % | 91.7 % | 92.6 % | 87.5 % | 60 % | 49 % | 3.15 | 3.93 | 4.40 |
| day+7 | 91.9 % | 90.9 % | 92.2 % | 86.9 % | 61 % | 48 % | 3.31 | 4.19 | 4.70 |

SkiNet has the lowest kilometre error at every horizon, matches or beats
LightGBM on open/closed from day+3 and catches more status changes from day+2.
A per-horizon weighted average of both (weights chosen on validation, stored as
`blend_weights`) adds 0.3-0.4 points of accuracy; it is reported, not shipped,
because `predict` serves the network alone. Day+1 AUC is 0.991.

As a go / no-go signal (same held-out seasons):

| Horizon | "Open" (p >= 0.9) | opened | "Closed" (p < 0.1) | opened | Undecided | ">= half the km" called | was right |
|---|---|---|---|---|---|---|---|
| day+1 | 47 % of days | 98.2 % | 41 % | 0.9 % | 11 % | 30 % | 94 % |
| day+3 | 44 % | 97.9 % | 38 % | 1.3 % | 18 % | 29 % | 92 % |
| day+7 | 40 % | 97.5 % | 35 % | 1.6 % | 24 % | 28 % | 90 % |

What was tried and not kept: an attention layer over the past days (no gain,
worse km; `--attention` still enables it) and training on perfect weather
(`--no-forecast-error`; same accuracy, worse km error at long leads).

Read the numbers with these limits in mind:

- The forecast error is simulated from a default curve checked against one week
  of archived runs. It will be re-measured as the archive grows.
- Most days repeat the previous day's status, so overall accuracy is high for
  any method. The informative figure is accuracy on the days the status changes.
- Even the 9 km grid does not see local wind at the lifts, snowmaking or
  management decisions (strikes, maintenance, low-demand closures). Single-day
  wind closures are the main source of misses.
- Announced opening and closing dates are not used: no archive of past
  announcements exists, and training on the actual dates would leak the answer.
- French Alps stations are not on Infonieve, so they are not covered. No public
  multi-season archive of daily openings was found for them; the `open-piste`
  community dataset publishes daily snapshots and is the lead to follow.

## Files

| File | Role |
|---|---|
| `neural/infonieve.py` | Catalog, history and live status scraping |
| `neural/weather.py` | ERA5, ERA5-Land and IFS (25 km, 9 km) extraction from the S3 bucket |
| `neural/forecast_error.py` | Forecast archive and measured forecast error per lead day |
| `neural/calendar_features.py` | Holidays, bridges and school-break flags |
| `neural/store.py` | SQLite corpus |
| `neural/build_corpus.py` | CLI to build/refresh the corpus |
| `neural/dataset.py` | Feature windows and targets |
| `neural/model.py` | SkiNet, scaling, save/load |
| `neural/train.py` | Season split, training, references, metrics |
| `neural/predict.py` | Forecast CLI |
| `neural/report.py` | HTML viewer |
| `neural/artifacts/` | `skinet.pt`, `metrics.json` (versioned); report and test predictions (generated) |
