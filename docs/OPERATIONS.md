# Operations

Day-to-day tasks for a running SkiPredictor instance. Install and systemd setup are in
[DEPLOYMENT.md](./DEPLOYMENT.md).

## Architecture

One process (`uvicorn app.main:app`) runs the FastAPI API, the APScheduler jobs and the
Telegram bot (in-process polling). Scheduled jobs, Europe/Madrid time:

| Job | When | What |
|---|---|---|
| Standard | 05:00, 10:00, 15:00 | Archive current forecasts, collect weather, predict (today included). |
| Extended | 20:00 | Same from tomorrow, plus webcam crowd analysis, scraping of today's actual station data, subscriber notifications and admin accuracy report. |
| Training | Sunday 21:00 | Retrain the ML models. |

The SQLite database (`data/processed/skipredictor.db`, or `SKIPREDICTOR_DB_PATH`) is the
single source of truth. Forecasts live in `current_forecasts`; each run archives the
previous ones into `past_forecasts`.

## Running

```bash
set -a; . ./.env; set +a
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In production: `sudo systemctl restart skipredictor`, logs with
`journalctl -u skipredictor -f`.

## Manual runs

```bash
# Prediction cycle now (--days-ahead 0 for today; --run-kind adhoc to keep it out of the bot)
.venv/bin/python scripts/collect_daily_data.py

# Scrape today's actual station status
.venv/bin/python data_sources/station_scraper.py

# Retrain the models
.venv/bin/python scripts/retrain_model.py

# Historical webcam snapshots + crowd analysis (--auto, or --start-date/--end-date/--stations)
.venv/bin/python -m scripts.collect_historical_webcams --auto
```

## Database

```bash
# Latest forecasts
sqlite3 data/processed/skipredictor.db \
  "SELECT station_id, prediction_date, open_probability, km_open, crowd_level, sky_condition, snow_type
   FROM current_forecasts ORDER BY station_id, prediction_date;"

# Metrics of the last training run
sqlite3 data/processed/skipredictor.db \
  "SELECT completed_at, metrics_json FROM training_runs ORDER BY completed_at DESC LIMIT 1;"
```

Main tables: `current_forecasts`, `past_forecasts`, `historical_actuals` (scraped real
status), `training_runs`, `feature_importances`, `evaluation_runs`, `crowd_analysis`,
`users` (API accounts), `notification_subscribers`. Schema: `storage/sqlite_store.py`.

## Forecast fields

Besides `open_probability`, `km_open` and `crowd_level`, each forecast has:

- `sky_condition`, from the Open-Meteo WMO weather code: `soleado`, `parcialmente nublado`,
  `nublado`, `niebla`, `nublado con nieve`, `tormenta`, `desconocido`.
- `snow_type`: Infonieve's snow quality when available, otherwise inferred from temperature
  and snowfall: `polvo`, `húmeda`, `dura`, `primavera`, `desconocido`.

Both appear in the API responses and in bot messages ("Cielo:", "Tipo de nieve:").

## Telegram bot

Commands: `/start`, `/help`, `/hoy`, `/manana`, `/tresdias` (3 days), `/semana` (7 days),
`/suscribir`, `/desuscribir`.

Run it alone for development:

```bash
export TELEGRAM_BOT_TOKEN='...'
.venv/bin/python -m bot.telegram_bot
```

### Push notifications

`/suscribir` adds the chat to `notification_subscribers`. The 20:00 job sends tomorrow's
forecast to every active subscriber. If Telegram answers "Forbidden" (the user blocked the
bot), the subscription is deactivated.

### Admin accuracy reports

With `ADMIN_TELEGRAM_IDS` set, the 20:00 job compares yesterday's 20:00 prediction for today
(`past_forecasts`) with today's real data (`historical_actuals`) and sends each admin a
report in Spanish: per-station open/closed match, km error, daily summary and 30-day
accumulated accuracy.

## Troubleshooting

**No forecasts**
1. Check the logs (`journalctl -u skipredictor`).
2. Check Open-Meteo:
   `curl "https://api.open-meteo.com/v1/forecast?latitude=43.05&longitude=-5.77&daily=snowfall_sum"`.
3. Make sure `ml/models/*.joblib` exist; otherwise run `scripts/retrain_model.py`.

**Bot not responding**
1. `GET /api/v1/status` reports whether the bot is active.
2. Check that `TELEGRAM_BOT_TOKEN` is in the service environment.
3. Look for bot startup errors in the logs.
