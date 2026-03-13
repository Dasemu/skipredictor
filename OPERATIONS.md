# SkiPredictor Operations Guide

This guide covers common administrative and maintenance tasks for the SkiPredictor system.

## Architecture

Single unified process: FastAPI + APScheduler + Telegram Bot (in-process).

**Scheduled tasks:**
- Standard (5h, 10h, 15h): archive forecasts, collect weather, generate predictions
- Extended (20h): same + webcam snapshot + crowd analysis + actuals scraping
- Training (Sunday 21h): retrain ML models

**Single source of truth:** `current_forecasts` / `past_forecasts` tables in SQLite.

## Database Management

The authoritative data source is the SQLite database at `data/processed/skipredictor.db`.

### Inspecting latest predictions
```bash
sqlite3 data/processed/skipredictor.db "SELECT * FROM current_forecasts ORDER BY station_id, prediction_date LIMIT 10;"
```

### Checking system status via CLI
```bash
.venv/bin/python -c "from storage import SQLiteStore; s=SQLiteStore(); print(f'DB Size: {s.db_path.stat().st_size/1024/1024:.2f} MB')"
```

## Setup (first time)

```bash
./setup.sh
```

This creates a venv, installs dependencies, downloads historical data, trains models, and collects webcam snapshots.

## Starting the unified daemon

```bash
source .venv/bin/activate
export TELEGRAM_BOT_TOKEN='your_token'
export JWT_SECRET_KEY='your_secret'
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

This starts FastAPI (REST API), APScheduler (scheduled tasks), and the Telegram bot (in-process polling).

## Manual Forecast Cycles

### Run a full prediction cycle now
```bash
.venv/bin/python scripts/collect_daily_data.py
```

### Scrape today's actual results
```bash
.venv/bin/python data_sources/station_scraper.py
```

## ML Model Operations

### Force manual retraining
```bash
.venv/bin/python scripts/retrain_model.py
```

### Inspecting model metrics
```bash
sqlite3 data/processed/skipredictor.db "SELECT metrics_json FROM training_runs ORDER BY completed_at DESC LIMIT 1;"
```

## Telegram Bot

### Running the bot standalone (dev)
```bash
export TELEGRAM_BOT_TOKEN='your_token'
.venv/bin/python -m bot.telegram_bot
```

## Troubleshooting

### Missing forecasts?
1. Check `data/pipeline.log`.
2. Verify Open-Meteo connectivity: `curl "https://api.open-meteo.com/v1/forecast?latitude=43.05&longitude=-5.77&daily=snowfall_sum"`
3. Ensure models exist in `ml/models/`.

### Bot not responding?
1. Check if the bot is active via `GET /api/v1/status`.
2. Ensure `TELEGRAM_BOT_TOKEN` is correctly exported in the environment.
3. Check uvicorn logs for bot startup errors.
