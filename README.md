# SkiPredictor

Forecasts for three ski stations in Northern Spain: **Valgrande-Pajares**, **San Isidro**
and **Fuentes de Invierno**. For each station and day it predicts the probability of
opening, the kilometres of open slopes and the crowd level.

## Features

- **Hybrid prediction**: deterministic rules (wind gust and minimum snow depth thresholds)
  take priority; ML models (Random Forest, Gradient Boosting, LightGBM) trained on 15+
  seasons of historical data refine the rest.
- **Automated pipeline**: weather from Open-Meteo and station status from Infonieve,
  collected and predicted several times a day by an internal scheduler, with weekly
  retraining.
- **Crowd analysis**: YOLO-based person detection on public webcam snapshots.
- **Telegram bot**: forecasts for today, tomorrow, 3 and 7 days, daily push notifications
  (`/suscribir`) and daily accuracy reports for admins.
- **REST API**: FastAPI backend with JWT authentication.
- **Mobile app**: Capacitor/React app in `mobile/`, released as an Android APK.

## Quick start

Requires Python 3.11+ and ~2 GB of disk.

```bash
git clone https://github.com/Dasemu/skipredictor.git
cd skipredictor
cp .env.example .env   # fill in TELEGRAM_BOT_TOKEN and JWT_SECRET_KEY
./setup.sh             # venv, dependencies, historical data, initial models
set -a; . ./.env; set +a
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

This single process serves the API, runs the scheduler and the Telegram bot.

## Neural forecaster

`neural/` is a standalone tool: one neural network for every station listed on
Infonieve for Spain, Andorra and the French Pyrenees, forecasting open/closed and
kilometres open for the next 7 days.

```bash
python -m neural.build_corpus all   # station catalog, 2009+ history, weather
python -m neural.train              # held-out evaluation + final model
python -m neural.predict            # forecast table
python -m neural.report             # HTML viewer: forecast, reliability, backtest
```

See [docs/NEURAL.md](docs/NEURAL.md) for data sources, the model and how it is evaluated.

## Documentation

- [Deployment](docs/DEPLOYMENT.md): server install, systemd, ML training.
- [Operations](docs/OPERATIONS.md): day-to-day tasks, bot, notifications, troubleshooting.
- [API specification](docs/API_SPEC.md): endpoints, schemas and authentication.
- [Roadmap](docs/TODO.md): status and planned features.

## License

MIT License - Copyright (c) 2026 Darío Sevilla
