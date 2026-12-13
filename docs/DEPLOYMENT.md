# Deployment

SkiPredictor runs as a single process (FastAPI + APScheduler + Telegram bot) on a Debian or
Ubuntu VPS/LXC under systemd. There is no Docker deployment.

## Requirements

- Python 3.11+
- ~2 GB of disk (ML/YOLO dependencies; YOLO weights download on first use)
- Outbound access to Open-Meteo, infonieve.es and the Telegram API

## Environment variables

Defined in `.env.example`; copy it to `.env` and fill it in.

| Variable | Required | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | for the bot | Without it the API runs but the bot and notifications are skipped. |
| `JWT_SECRET_KEY` | yes | Signs the API's JWTs. |
| `ADMIN_TELEGRAM_IDS` | no | Comma-separated Telegram IDs that receive daily accuracy reports. |
| `SKIPREDICTOR_DB_PATH` | no | Overrides the SQLite path (default `data/processed/skipredictor.db`). |

The application does not read `.env` by itself: load it in the shell (`set -a; . ./.env; set +a`)
or through systemd's `EnvironmentFile`. `setup.sh` loads it when present.

## Install

```bash
git clone https://github.com/Dasemu/skipredictor.git
cd skipredictor
cp .env.example .env   # then edit it
./setup.sh
```

`setup.sh` creates `.venv`, installs `requirements.txt`, creates `data/` and `ml/models/`,
builds the historical dataset, downloads historical webcam snapshots with crowd analysis,
and trains the models.

## ML training

First-time training from the full history (16+ seasons from infonieve.es plus matching
Open-Meteo weather):

```bash
.venv/bin/python data_sources/infonieve_historical.py   # download station history
.venv/bin/python -m scripts.build_full_dataset          # build dataset and train
```

`--skip-training` builds the dataset only. Results go to the SQLite database and
`ml/models/*.joblib` (both per-server, not versioned).

Retrain with the accumulated data (the scheduler also does this every Sunday at 21:00):

```bash
.venv/bin/python scripts/retrain_model.py
```

## systemd service

Create `/etc/systemd/system/skipredictor.service`, adjusting user and paths:

```ini
[Unit]
Description=SkiPredictor (API, scheduler and Telegram bot)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=skipredictor
WorkingDirectory=/opt/skipredictor
EnvironmentFile=/opt/skipredictor/.env
ExecStart=/opt/skipredictor/.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now skipredictor
```

## Monitoring

- Logs go to stdout/stderr: `journalctl -u skipredictor -f`.
- Health (public): `GET /api/v1/health`.
- Status (JWT required): `GET /api/v1/status`, with last/next runs, training info and bot state.
