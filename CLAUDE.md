# CLAUDE.md

## Overview
SkiPredictor forecasts the next days' status of three ski stations in Northern Spain
(Valgrande-Pajares, San Isidro, Fuentes de Invierno): open probability, km open and crowd
level. It combines a rules engine, ML models (scikit-learn, LightGBM) and YOLO webcam crowd
detection, and serves results through a FastAPI backend and a Telegram bot. `mobile/` is a
separate Capacitor/React app.

## Commands
- Setup: `./setup.sh` (creates `.venv`, installs `requirements.txt`, downloads historical
  data, trains initial models).
- Run (API + scheduler + Telegram bot, one process):
  `.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`.
  The bot only starts if `TELEGRAM_BOT_TOKEN` is set.
- Test: `.venv/bin/python -m pytest` (pytest is not in `requirements.txt`; install it).
- Lint: none for Python. `mobile/`: `npm run lint` (ESLint) and `npm run build` (tsc + vite).
- Full dataset build + training: `.venv/bin/python scripts/build_full_dataset.py`.
- Retrain models: `.venv/bin/python scripts/retrain_model.py`.
- Neural forecaster (standalone, see `docs/NEURAL.md`): `python -m neural.build_corpus all`,
  `python -m neural.train`, `python -m neural.predict`, `python -m neural.report`,
  `python -m neural.forecast_error` (archives forecast runs; also run by `build_corpus weather`).
- CI (`.github/workflows/ci.yml`) runs pytest, then `npm ci`, lint and build in `mobile/`.

## Architecture
```
data_sources/  weather (Open-Meteo), station scraping (infonieve.es), webcams, YOLO crowd
pipeline/      dataset build + feature engineering
ml/            training/evaluation; models saved to ml/models/*.joblib (not versioned)
predictor/     rules.py -> ml_predictor.py -> hybrid_predictor.py, accuracy.py
storage/       sqlite_store.py, the single source of truth (data/processed/skipredictor.db)
app/           FastAPI (api/), APScheduler jobs (scheduler/tasks.py), lifespan in main.py
bot/           Telegram bot, run in-process by app/main.py
scripts/       entry points: daily collection, full dataset build, retrain, webcam history
config/        stations.yaml (per-station params), features.yaml (variables, targets)
```
- Scheduler (Europe/Madrid): forecasts at 05:00, 10:00, 15:00; extended run at 20:00
  (also webcams, crowd analysis, actuals, push notifications); retrain Sundays 21:00.
- Models: `station_open` RandomForestClassifier, `km_open` GradientBoostingRegressor,
  `crowd_level` LGBMClassifier.
- Bot commands: `/start`, `/help`, `/hoy`, `/manana`, `/tresdias`, `/semana`,
  `/suscribir`, `/desuscribir`. User-facing text is in Spanish.
- Details: `docs/DEPLOYMENT.md`, `docs/OPERATIONS.md`, `docs/API_SPEC.md`, `docs/TODO.md`.

## Prediction rules
- Hybrid pipeline: evaluate rules, then ML (only if rules don't close the station), then
  merge in `HybridPredictor`.
- Rules win over ML whenever physics or safety makes the outcome deterministic. Current
  rules: wind gust >= `wind_closure_threshold` closes the station; snow depth below
  `minimum_snow_depth` closes it and sets km to 0.
- ML is for probabilistic refinement when rules are inconclusive. The dataset is small:
  prefer tree-based models, cross-validation and feature-importance checks; no deep learning.
- Predictions must be reproducible.

`neural/` is a separate, self-contained forecaster (one network for ~60 stations in Spain,
Andorra and the French Pyrenees). It has its own corpus (`data/neural/corpus.db`) and does
not import from or feed the legacy pipeline, API or bot.

## Conventions
- Station parameters (coordinates, altitude, thresholds, max km, webcams) live in
  `config/stations.yaml`; weather variables, engineered features and targets in
  `config/features.yaml`. Never hardcode them.
- SQLite is the only store; no CSV/JSON fallbacks for data the DB owns.
- Data collectors log their work and handle scraper failures (layout changes, HTML instead
  of images) instead of crashing.
- Every module has a docstring; core components have unit tests in `tests/`.
- Keep dependencies minimal; `requirements.txt` is already heavy.

## Workflow quirks
- Put worktrees under `.tmp/` (gitignored), e.g.
  `git worktree add .tmp/<topic> -b feat/<topic> origin/development`; `cd` into it before
  editing, and remove the worktree before deleting its branch (see `LESSONS.md`).
- Production runs on the server unless told otherwise, even when iterating locally.

## Deployment
VPS/LXC under systemd (no Docker), one uvicorn process. Systemd unit and install steps:
`docs/DEPLOYMENT.md`; day-to-day tasks: `docs/OPERATIONS.md`. Env vars: `.env.example`.

## Gotchas
- `ultralytics`/`opencv-python-headless` and `lightgbm` make installs ~2 GB. Crowd analysis
  uses `yolov11m.pt`, downloaded on first use; the committed `yolov8n.pt` is not used.
- The app does not load `.env`: export it in the shell or use systemd's `EnvironmentFile`.
- Logs go to stdout (journald in production); there are no log files.
- Historical webcam downloads must resolve the real image URL or they silently save HTML
  as `.jpg` (see `LESSONS.md`).
- `data/` and `ml/models/*.joblib` are per-server and not versioned.
- `neural/` reads weather from Open-Meteo's public S3 bucket (`omfiles` + `s3fs`), not the
  HTTP API, which rate-limits shared IPs. Per-variable ERA5 directories differ in which
  year/chunk files exist, so list them instead of computing names.
- Infonieve's history TSV lags ~4 days and marks "no report" with an empty status or
  `idestado=0`; neither means closed. `neural/infonieve.py` holds the label rules.
- Open-Meteo's bucket keeps IFS forecast runs for about nine days: run `build_corpus weather`
  daily or the forecast archive (real forecast error) gets holes.
- Changing `neural/dataset.py` feature lists invalidates `neural/artifacts/skinet.pt`; retrain.
- Evaluate by season, never with shuffled folds: consecutive days are near-duplicates.

## Git workflow

```
feat/* ─┐
fix/*  ─┴─► development ──(release PR)──► main
                            hotfix/* ───► main
```

- `main` holds released code; `development` is the integration branch and the default branch.
  Both are protected: no deletion, no force push, no direct commits. Changes land only through
  PRs with green CI.
- New work: branch from `development` as `feat/<topic>` or `fix/<topic>` and open the PR against
  `development`. This also applies to Claude Code worktrees and cloud sessions: never use
  `claude/*` or other prefixes, and never target `main` from a feature branch.
- Urgent production fix: branch from `main` as `hotfix/<topic>` and open the PR against `main`.
  CI merges `main` back into `development` afterwards.
- Release: PR from `development` to `main`, merged with a merge commit (no squash or rebase).
- Head branches are deleted automatically after the merge.
- CI (`.github/workflows/ci.yml`, job `ci`) runs lint, tests and build on every push to every
  branch and on every PR. It must pass before merging.
- Versioning is automatic (`.github/workflows/version.yml`), `X.Y.Z` starting at `1.0.0`:
  a merge into `development` bumps Z; `development` → `main` bumps Y and resets Z; `hotfix/*` →
  `main` bumps Z. Every bump on `main` is tagged `vX.Y.Z`. X is only bumped by hand, in a PR that
  edits the files listed in `.github/version-files`. Never change the version otherwise, and leave
  `version-bot` commits alone.
- Packages: `.github/workflows/release.yml` builds the Android APK (debug-signed) of the
  `mobile/` app on every `vX.Y.Z` tag (every merge into `main`) and attaches it to the release.
