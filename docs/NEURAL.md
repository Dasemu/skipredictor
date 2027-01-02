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
python -m neural.train                 # ~15 min on 4 CPU cores: evaluation + final model
python -m neural.predict               # forecast table for every station
python -m neural.report                # neural/artifacts/report.html (forecast, reliability, backtest)
```

Daily refresh (incremental, ~15 min, almost all of it reading forecast files):

```bash
python -m neural.build_corpus status   # current season + today's live report
python -m neural.build_corpus weather  # new reanalysis days + latest forecast run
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

The weather comes from the `openmeteo` S3 bucket (read anonymously with
`omfiles` + `s3fs`), not from the Open-Meteo HTTP API: no key, no daily request
limit, and history and forecast share grid and units. Temperatures are moved
from the grid-cell altitude to the station's mean altitude with a standard
lapse rate (6.5 °C/km).

Everything is stored in `data/neural/corpus.db` (tables `stations`,
`status_daily`, `weather_daily`). It is not versioned; rebuild it per machine.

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

- Past: 21 days of weather, status, km fraction, snow depth and weekday.
- Future: 7 days of forecast weather, weekday, what the station did on that
  weekday in the last four weeks, and its usual behaviour that week of the year
  in earlier seasons.
- Context: altitudes, size, location, season-to-date snowfall and melt
  (positive degree-days), recent open rate, and a learned station embedding.

A GRU encodes the past, a second GRU rolls over the forecast days, and two
heads output the open probability and the fraction of kilometres open. Outputs
are expressed as a correction to "tomorrow looks like today". The shipped model
is an ensemble of 4 networks with per-horizon temperature scaling.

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
trained on 2009-2021, validated on 2022-2023):

| Horizon | SkiNet acc. | LightGBM acc. | Persistence acc. | SkiNet acc. on status changes | SkiNet km MAE | LightGBM km MAE | Persistence km MAE |
|---|---|---|---|---|---|---|---|
| day+1 | 95.9 % | 96.3 % | 95.0 % | 24 % | 1.83 | 2.04 | 2.11 |
| day+2 | 94.0 % | 94.7 % | 92.4 % | 33 % | 2.27 | 2.54 | 2.74 |
| day+3 | 93.1 % | 93.8 % | 90.8 % | 39 % | 2.59 | 2.93 | 3.25 |
| day+4 | 92.5 % | 93.2 % | 89.3 % | 44 % | 2.84 | 3.19 | 3.71 |
| day+5 | 91.9 % | 92.6 % | 88.0 % | 47 % | 3.04 | 3.44 | 4.08 |
| day+6 | 91.5 % | 92.0 % | 87.5 % | 48 % | 3.17 | 3.56 | 4.40 |
| day+7 | 91.3 % | 91.7 % | 86.9 % | 49 % | 3.29 | 3.74 | 4.70 |

SkiNet has the lowest kilometre error at every horizon and clearly beats
persistence. LightGBM is still about 0.4 points more accurate on open/closed;
averaging both models did not improve on LightGBM, so no blend is shipped.
Day+1 AUC is 0.991 and probabilities are reasonably well calibrated (see the report).

Read the numbers with these limits in mind:

- The test uses reanalysis weather as if it were the forecast. Real forecasts
  add their own error, growing with lead time, so live accuracy beyond 2–3 days
  will be lower than measured here.
- Most days repeat the previous day's status, so overall accuracy is high for
  any method. The informative figure is accuracy on the days the status
  changes, which is far lower: openings and closures remain hard to call.
- ERA5 is a 25 km grid. It does not see local wind at the lifts, snowmaking or
  management decisions (strikes, maintenance, low-demand closures).
- French Alps stations are not on Infonieve, so they are not covered.

## Files

| File | Role |
|---|---|
| `neural/infonieve.py` | Catalog, history and live status scraping |
| `neural/weather.py` | ERA5 and IFS extraction from the S3 bucket |
| `neural/store.py` | SQLite corpus |
| `neural/build_corpus.py` | CLI to build/refresh the corpus |
| `neural/dataset.py` | Feature windows and targets |
| `neural/model.py` | SkiNet, scaling, save/load |
| `neural/train.py` | Season split, training, references, metrics |
| `neural/predict.py` | Forecast CLI |
| `neural/report.py` | HTML viewer |
| `neural/artifacts/` | `skinet.pt`, `metrics.json` (versioned); report and test predictions (generated) |
