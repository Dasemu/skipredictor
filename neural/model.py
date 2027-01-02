"""SkiNet: a sequence model that forecasts open/closed and kilometres open.

A GRU reads the last weeks of weather and station status; a second GRU rolls
forward over the forecast days, fed with each day's weather forecast, and two
heads give the open probability and the fraction of kilometres open.
One model serves every station: a learned station embedding captures what is
particular to each one, and index 0 stands for stations never seen in training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from neural.dataset import CONTEXT_FEATURES, FUTURE_FEATURES, HORIZON, PAST_FEATURES, Samples

DEFAULT_MODEL = Path(__file__).resolve().parent / "artifacts" / "skinet.pt"


class SkiNet(nn.Module):
    def __init__(self, n_stations: int, hidden: int = 128, embedding: int = 16, dropout: float = 0.2,
                 attention: bool = False):
        super().__init__()
        self.station = nn.Embedding(n_stations + 1, embedding)
        self.encoder = nn.GRU(len(PAST_FEATURES), hidden, batch_first=True)
        self.context = nn.Sequential(
            nn.Linear(len(CONTEXT_FEATURES) + embedding, hidden), nn.GELU(), nn.Dropout(dropout))
        self.bridge = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh())
        self.decoder = nn.GRU(len(FUTURE_FEATURES) + hidden, hidden, batch_first=True)
        # Optionally each forecast day looks back at every past day, not only at the summary.
        self.attention = nn.MultiheadAttention(hidden, 4, dropout=dropout, batch_first=True) if attention else None
        width = 3 * hidden if attention else 2 * hidden
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 2))
        # Forecasts start from "tomorrow looks like today" and learn the correction.
        self.stay_open = nn.Parameter(torch.full((HORIZON,), 2.0))
        self.stay_km = nn.Parameter(torch.full((HORIZON,), 1.0))

    def forward(self, past, future, context, station, today):
        ctx = self.context(torch.cat([context, self.station(station)], dim=1))
        encoded, state = self.encoder(past)
        h0 = self.bridge(torch.cat([state[-1], ctx], dim=1)).unsqueeze(0)
        ctx_steps = ctx.unsqueeze(1).expand(-1, future.shape[1], -1)
        decoded, _ = self.decoder(torch.cat([future, ctx_steps], dim=2), h0)
        parts = [decoded, ctx_steps]
        if self.attention is not None:
            parts.append(self.attention(decoded, encoded, encoded, need_weights=False)[0])
        out = self.head(torch.cat(parts, dim=2))
        open_today, km_today = today[:, :1], today[:, 1:].clamp(0.02, 0.98)
        open_logit = out[..., 0] + self.stay_open * (2 * open_today - 1)
        km_logit = out[..., 1] + self.stay_km * torch.logit(km_today)
        return open_logit, km_logit  # km_logit: fraction of kilometres open (0 when closed)


SKEWED = {"precip", "snowfall", "snow_7", "snow_30", "snow_season", "pdd_7", "pdd_30", "rain_7",
          "days_since_open", "season_open_days", "gust_max", "wind_mean",
          "h_precip", "h_snowfall", "h_gust_max", "h_wind_mean"}
BLOCKS = {"past": PAST_FEATURES, "future": FUTURE_FEATURES, "context": CONTEXT_FEATURES}


class Scaler:
    """Log-compresses heavy-tailed inputs, then standardises with training-set statistics."""

    def __init__(self, stats: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.stats = stats

    @staticmethod
    def _compress(name: str, values: np.ndarray) -> np.ndarray:
        values = values.copy()
        skewed = [i for i, feature in enumerate(BLOCKS[name]) if feature in SKEWED]
        values[..., skewed] = np.log1p(np.clip(values[..., skewed], 0, None))
        return values

    @classmethod
    def fit(cls, samples: Samples) -> "Scaler":
        stats = {}
        for name in BLOCKS:
            values = cls._compress(name, getattr(samples, name))
            flat = values.reshape(-1, values.shape[-1])
            stats[name] = (np.nanmean(flat, axis=0), np.nanstd(flat, axis=0) + 1e-6)
        return cls(stats)

    def block(self, name: str, values: np.ndarray) -> torch.Tensor:
        mean, std = self.stats[name]
        values = (self._compress(name, values) - mean) / std
        return torch.from_numpy(np.nan_to_num(values, nan=0.0).astype("float32"))

    def transform(self, samples: Samples) -> dict[str, torch.Tensor]:
        out = {name: self.block(name, getattr(samples, name)) for name in BLOCKS}
        out["station"] = torch.from_numpy(samples.station)
        out["today"] = torch.from_numpy(
            samples.meta[["open_today", "km_frac_today"]].to_numpy("float32").copy())
        return out


def predict(models: list[SkiNet], scaler: Scaler, samples: Samples,
            temperature: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble mean of the open probability and of the expected fraction of km open."""
    inputs = scaler.transform(samples)
    temperature = np.ones(HORIZON, "float32") if temperature is None else temperature
    scale = torch.from_numpy(np.asarray(temperature, "float32"))
    probs, fracs = [], []
    with torch.no_grad():
        for model in models:
            model.eval()
            p, f = [], []
            for i in range(0, len(samples), 4096):
                batch = slice(i, i + 4096)
                logit, km = model(inputs["past"][batch], inputs["future"][batch], inputs["context"][batch],
                                  inputs["station"][batch], inputs["today"][batch])
                p.append(torch.sigmoid(logit / scale))
                f.append(torch.sigmoid(km))
            probs.append(torch.cat(p))
            fracs.append(torch.cat(f))
    return torch.stack(probs).mean(0).numpy(), torch.stack(fracs).mean(0).numpy()


def save(path: Path, models: list[SkiNet], scaler: Scaler, station_index: dict[str, int],
         temperature: np.ndarray, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {**info, "attention": models[0].attention is not None}
    torch.save({
        "states": [m.state_dict() for m in models],
        "scaler": {k: (v[0].tolist(), v[1].tolist()) for k, v in scaler.stats.items()},
        "station_index": station_index,
        "temperature": np.asarray(temperature).tolist(),
        "features": BLOCKS,
        "info": info,
    }, path)


def load(path: Path = DEFAULT_MODEL):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["features"] != BLOCKS:
        raise ValueError("Model was trained with a different feature set; retrain it.")
    models = []
    for state in blob["states"]:
        model = SkiNet(len(blob["station_index"]), attention=bool(blob["info"].get("attention", False)))
        model.load_state_dict(state)
        models.append(model)
    scaler = Scaler({k: (np.array(v[0], "float32"), np.array(v[1], "float32"))
                     for k, v in blob["scaler"].items()})
    return models, scaler, blob["station_index"], np.array(blob["temperature"], "float32"), blob["info"]
