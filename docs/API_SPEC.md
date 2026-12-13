# SkiPredictor API Specification v1

Base URL: `/api/v1`

All responses use JSON. Dates are ISO 8601 strings (`YYYY-MM-DD`). Timestamps are ISO 8601 strings (e.g. `2026-03-13T10:00:00+01:00`); forecast and training timestamps are returned as stored in SQLite.

Both routers (`app/api/routes.py` and `app/api/auth.py`) are mounted by `app/main.py` under the `/api/v1` prefix. FastAPI's default interactive docs (`/docs`, `/openapi.json`) are also available.

Errors use FastAPI's standard body `{"detail": "..."}`. Request validation failures return `422`.

---

## Authentication

All endpoints except `/health`, `/auth/register`, and `/auth/login` require a valid JWT bearer token (`Authorization: Bearer <token>`).

- Tokens are obtained with `POST /auth/login` after creating an account with `POST /auth/register`.
- Tokens are signed with HS256 using the `JWT_SECRET_KEY` environment variable (required; if it is unset, endpoints that create or validate tokens fail with a server error). Claims: `sub` (user id), `email`, `iat`, `exp`.
- Tokens expire 14 days after issue. There is no refresh endpoint; log in again.
- Passwords are stored as bcrypt hashes.
- A missing, invalid or expired token returns `401`: `{"detail": "Not authenticated"}` when the header is missing, `{"detail": "login required"}` otherwise.

### `POST /api/v1/auth/register`

Create a new user account.

**Request Body:**
```json
{
  "email": "user@example.com",
  "password": "securepassword123"
}
```
- `email`: string, min length 3 (no email-format validation)
- `password`: string, min length 8

**Response 201:**
```json
{
  "id": 1,
  "email": "user@example.com"
}
```

**Errors:** `409` (`"email already registered"`), `422` (validation).

---

### `POST /api/v1/auth/login`

Obtain a JWT valid for 14 days. Uses the OAuth2 password flow (`application/x-www-form-urlencoded` form data).

**Request Body (form data):**
- `username`: the account email
- `password`: the account password

**Response 200:**
```json
{
  "access_token": "eyJhbG...",
  "token_type": "bearer"
}
```

**Errors:** `401` (`"invalid credentials"`), `422` (missing form fields).

---

## Stations

### `GET /api/v1/stations`

List all tracked ski stations with metadata, read from `config/stations.yaml`. Requires auth.

**Fields:** `station_id` (str), `name` (str), `max_km` (float), `latitude` (float), `longitude` (float), `altitude` (int), `wind_closure_threshold_kmh` (int), `min_snow_depth_cm` (int).

**Response 200:**
```json
{
  "stations": [
    {
      "station_id": "pajares",
      "name": "Valgrande-Pajares",
      "max_km": 22.0,
      "latitude": 43.05,
      "longitude": -5.77,
      "altitude": 1505,
      "wind_closure_threshold_kmh": 80,
      "min_snow_depth_cm": 30
    }
  ]
}
```

---

## Forecasts

### `GET /api/v1/forecast`

Get the latest forecast for **all stations** (the rows of `current_forecasts`, grouped by station and ordered by date). Requires auth. The number of days per station depends on the weather data available at the last run.

**Response 200:**
```json
{
  "generated_at": "2026-03-13T10:00:00+01:00",
  "run_hour": 10,
  "stations": {
    "pajares": {
      "station_id": "pajares",
      "name": "Valgrande-Pajares",
      "days": [
        {
          "date": "2026-03-13",
          "open_probability": 0.85,
          "open_label": "Abierta",
          "km_open": 18.5,
          "max_km": 22.0,
          "crowd_level": "medium",
          "sky_condition": "nublado",
          "snow_type": "húmeda",
          "weather_summary": "Nublado | Tª -2–2 °C | Nieve 5 cm | Lluvia 2.0 mm | Rachas 25 km/h",
          "rule_notes": [],
          "prediction_source": "hybrid"
        }
      ]
    }
  }
}
```

**Notes:**
- `generated_at` and `run_hour` are `null` and `stations` is `{}` when no forecast has been stored yet.
- Day fields: `date` (str), `open_probability` (float, nullable), `open_label` (str, nullable), `km_open` (float, nullable), `max_km` (float, nullable), `crowd_level` (str, nullable), `sky_condition` (str, nullable), `snow_type` (str, nullable), `weather_summary` (str, nullable), `rule_notes` (list of str), `prediction_source` (str, nullable).
- `open_label` is derived from `open_probability`: `"Abierta"` (>=0.70), `"Probable apertura"` (>=0.40), `"Cerrada"` (<0.40); `null` if the probability is `null`.
- `run_hour` is the hour of the run that produced the forecast. The 20:00 extended run omits today (`days[0]` is tomorrow); the 05:00, 10:00 and 15:00 runs include today.

---

### `GET /api/v1/forecast/{station_id}`

Get the latest forecast for a **single station**. Requires auth.

**Path parameters:**
- `station_id`: a station key from `config/stations.yaml` (currently `pajares` | `sanisidro` | `fuentes`)

**Response 200:**
```json
{
  "generated_at": "2026-03-13T10:00:00+01:00",
  "run_hour": 10,
  "station_id": "pajares",
  "name": "Valgrande-Pajares",
  "days": [ ... ]
}
```

`days` has the same shape as in `GET /forecast`. If no forecast is stored for the station, `generated_at` and `run_hour` are `null` and `days` is `[]`.

**Errors:** `404` if the station id is unknown (`"Station '<id>' not found. Valid: ..."`).

---

### `GET /api/v1/forecast/history`

Get past forecast rows (archived from `current_forecasts` when a new run replaces them), newest `generated_at` first. Requires auth.

**Query parameters:**
- `station_id` (optional): filter by station (not validated against the station list; unknown ids return no rows)
- `date_from` (optional): earliest `prediction_date` (`YYYY-MM-DD`, string comparison, no format validation)
- `date_to` (optional): latest `prediction_date` (`YYYY-MM-DD`, same caveat)
- `limit` (optional, default 50, min 1, max 200): number of rows to return
- `offset` (optional, default 0, min 0): pagination offset

Out-of-range `limit`/`offset` return `422`.

**Response 200:**
```json
{
  "total": 150,
  "limit": 50,
  "offset": 0,
  "runs": [
    {
      "generated_at": "2026-03-13T05:00:00+01:00",
      "run_hour": 5,
      "prediction_date": "2026-03-13",
      "station_id": "pajares",
      "open_probability": 0.85,
      "km_open": 18.5,
      "crowd_level": "medium",
      "prediction_source": "hybrid"
    }
  ]
}
```

Each item in `runs` is one archived station/day row. `total` is the number of rows matching the filters (ignoring `limit`/`offset`). Fields: `generated_at` (str), `run_hour` (int), `prediction_date` (str), `station_id` (str), `open_probability`, `km_open` (floats, nullable), `crowd_level`, `prediction_source` (str, nullable).

---

## System

### `GET /api/v1/health`

Public health check endpoint (no auth). `timestamp` is the server's current local time.

**Response 200:**
```json
{
  "status": "ok",
  "timestamp": "2026-03-13T10:15:00+01:00"
}
```

---

### `GET /api/v1/status`

System status: last forecast run, next scheduled run, model info, bot status. Requires auth.

**Response 200:**
```json
{
  "last_forecast_run": "2026-03-13T10:00:00+01:00",
  "next_forecast_run": "2026-03-13T15:00:00+01:00",
  "last_training_run": "2026-03-08T21:00:12+01:00",
  "next_training_run": "2026-03-15T21:00:00+01:00",
  "models": {
    "station_open": "station_open",
    "km_open": "km_open",
    "crowd_level": "crowd_level"
  },
  "telegram_bot_active": true,
  "stations_count": 3,
  "database_size_mb": 8.1
}
```

**Fields:**
- `last_forecast_run` (str, nullable): `generated_at` of the stored current forecast.
- `next_forecast_run`, `next_training_run` (str, nullable): next APScheduler fire times, computed when the app starts (null if unavailable).
- `last_training_run` (str, nullable): latest `completed_at` in `training_runs`.
- `models` (object, str to str): one entry per `ml/models/*.joblib` file, keyed and valued by the file stem (e.g. `station_open`).
- `telegram_bot_active` (bool): true only if the in-process bot started (requires `TELEGRAM_BOT_TOKEN`).
- `stations_count` (int): number of stations in `config/stations.yaml`.
- `database_size_mb` (float): SQLite file size rounded to 1 decimal; `0.0` if the file does not exist.

---

## Internal Schedule

The FastAPI lifespan (`app/main.py`) starts a `BackgroundScheduler` (timezone Europe/Madrid) and, if `TELEGRAM_BOT_TOKEN` is set, the Telegram bot in the same process:

| Time (Europe/Madrid) | Task |
|---|---|
| 05:00, 10:00, 15:00 | Standard forecast run (today included) |
| 20:00 | Extended forecast run (from tomorrow), plus webcams, crowd analysis, actuals and notifications |
| Sunday 21:00 | ML model retraining |

---

## Storage Schema (SQLite)

### `users`
| Column | Type |
|---|---|
| id | INTEGER PK |
| email | TEXT UNIQUE |
| password_hash | TEXT |
| created_at | TEXT |
| last_login_at | TEXT |

### `current_forecasts` / `past_forecasts`
| Column | Type |
|---|---|
| id | INTEGER PK |
| generated_at | TEXT |
| run_hour | INTEGER |
| station_id | TEXT |
| prediction_date | TEXT |
| open_probability | REAL |
| km_open | REAL |
| crowd_level | TEXT |
| sky_condition | TEXT |
| snow_type | TEXT |
| weather_summary | TEXT |
| rule_notes_json | TEXT |
| prediction_source | TEXT |

### `notification_subscribers`
| Column | Type |
|---|---|
| id | INTEGER PK |
| telegram_chat_id | INTEGER UNIQUE |
| telegram_username | TEXT |
| subscribed_at | TEXT |
| active | INTEGER |

### `training_runs`
| Column | Type |
|---|---|
| id | INTEGER PK |
| started_at | TEXT |
| completed_at | TEXT |
| dataset_table | TEXT |
| dataset_rows | INTEGER |
| metrics_json | TEXT |
| models_dir | TEXT |
