"""Train and evaluate SkiNet with a split by season (no leakage between days).

Usage:
    python -m neural.train             # evaluate on held-out seasons, then fit the final model
    python -m neural.train --eval-only # only the held-out evaluation

The evaluation model never sees the validation or test seasons. Its scores,
next to two references (persistence and LightGBM), go to
``neural/artifacts/metrics.json``. The final model is then refitted on every
season for the number of epochs the evaluation found best.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from neural import store
from neural.dataset import HORIZON, Samples, build_samples
from neural.model import DEFAULT_MODEL, Scaler, SkiNet, predict, save

logger = logging.getLogger("neural.train")

VAL_SEASONS = 2
TEST_SEASONS = 3
ENSEMBLE = 4
MAX_EPOCHS = 14
PATIENCE = 5
BATCH = 512
STATION_DROPOUT = 0.05  # share of samples trained as an "unknown" station
KM_WEIGHT = 2.0


def split_by_season(samples: Samples) -> tuple[Samples, Samples, Samples, dict]:
    seasons = sorted(samples.meta["season"].unique())
    if len(seasons) <= VAL_SEASONS + TEST_SEASONS:
        raise ValueError(f"Need more than {VAL_SEASONS + TEST_SEASONS} seasons to split, found {len(seasons)}.")
    test = seasons[-TEST_SEASONS:]
    val = seasons[-TEST_SEASONS - VAL_SEASONS:-TEST_SEASONS]
    season = samples.meta["season"].to_numpy()
    parts = (samples.subset(season < val[0]), samples.subset(np.isin(season, val)),
             samples.subset(np.isin(season, test)))
    info = {"train_seasons": [int(seasons[0]), int(val[0] - 1)],
            "val_seasons": [int(s) for s in val], "test_seasons": [int(s) for s in test]}
    return (*parts, info)


def loss_fn(logit, km_logit, target_open, target_km):
    known = ~torch.isnan(target_open)
    bce = nn.functional.binary_cross_entropy_with_logits(logit[known], target_open[known])
    km_known = ~torch.isnan(target_km)
    km = nn.functional.l1_loss(torch.sigmoid(km_logit[km_known]), target_km[km_known])
    return bce + KM_WEIGHT * km


def fit(train: Samples, scaler: Scaler, n_stations: int, seed: int, epochs: int,
        val: Samples | None = None) -> tuple[SkiNet, int]:
    """Train one model. With ``val`` it early-stops and returns the best epoch."""
    torch.manual_seed(seed)
    model = SkiNet(n_stations)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=2e-3, total_steps=epochs * (len(train) // BATCH + 1))
    x = scaler.transform(train)
    y_open, y_km = torch.from_numpy(train.open), torch.from_numpy(train.km_frac)
    if val is not None:
        vx = scaler.transform(val)
        vy_open, vy_km = torch.from_numpy(val.open), torch.from_numpy(val.km_frac)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, stale = float("inf"), None, epochs, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator)
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            station = x["station"][idx].clone()
            station[torch.rand(len(idx), generator=generator) < STATION_DROPOUT] = 0
            logit, km = model(x["past"][idx], x["future"][idx], x["context"][idx], station, x["today"][idx])
            loss = loss_fn(logit, km, y_open[idx], y_km[idx])
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        if val is None:
            continue
        model.eval()
        with torch.no_grad():
            logit, km = model(vx["past"], vx["future"], vx["context"], vx["station"], vx["today"])
            val_loss = float(loss_fn(logit, km, vy_open, vy_km))
        logger.info("seed %d epoch %d val loss %.4f", seed, epoch, val_loss)
        if val_loss < best - 1e-4:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def fit_temperature(models, scaler, val: Samples) -> np.ndarray:
    """Per-horizon temperature scaling so probabilities are calibrated on validation data."""
    prob, _ = predict(models, scaler, val)
    logit = np.log(np.clip(prob, 1e-6, 1 - 1e-6) / np.clip(1 - prob, 1e-6, 1))
    grid = np.linspace(0.5, 3.0, 51)
    out = np.ones(HORIZON, "float32")
    for h in range(HORIZON):
        known = ~np.isnan(val.open[:, h])
        y, z = val.open[known, h], logit[known, h]
        losses = []
        for t in grid:
            p = np.clip(1 / (1 + np.exp(-z / t)), 1e-6, 1 - 1e-6)
            losses.append(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        out[h] = grid[int(np.argmin(losses))]
    return out


def score(samples: Samples, prob: np.ndarray, km_frac: np.ndarray) -> dict:
    """Per-horizon metrics. ``km_frac`` is the predicted fraction of kilometres open."""
    km_total = samples.meta["km_total"].to_numpy()[:, None]
    today = samples.meta["open_today"].to_numpy()
    rows = {}
    for h in range(HORIZON):
        known = ~np.isnan(samples.open[:, h])
        y, p = samples.open[known, h], prob[known, h]
        changed = y != today[known]
        km_known = known & ~np.isnan(samples.km_frac[:, h]) & ~np.isnan(km_total[:, 0])
        km_error = np.abs(km_frac[km_known, h] - samples.km_frac[km_known, h])
        rows[f"day+{h + 1}"] = {
            "n": int(known.sum()),
            "accuracy": float(((p >= 0.5) == y).mean()),
            "accuracy_when_status_changes": float(((p[changed] >= 0.5) == y[changed]).mean()),
            "share_of_days_status_changes": float(changed.mean()),
            "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None,
            "brier": float(((p - y) ** 2).mean()),
            "km_mae": float((km_error * km_total[km_known, 0]).mean()),
            "km_frac_mae": float(km_error.mean()),
        }
    return rows


def persistence(samples: Samples) -> tuple[np.ndarray, np.ndarray]:
    """Reference 1: every future day repeats today's status and kilometres."""
    today = samples.meta["open_today"].to_numpy("float32")[:, None]
    km = samples.meta["km_frac_today"].to_numpy("float32")[:, None]
    return np.repeat(today, HORIZON, 1), np.repeat(km, HORIZON, 1)


def lightgbm_reference(train: Samples, test: Samples) -> tuple[np.ndarray, np.ndarray]:
    """Reference 2: gradient boosting on the same information, one model per horizon."""
    import lightgbm as lgb

    def table(s: Samples) -> np.ndarray:
        return np.hstack([s.context, s.past[:, -7:].reshape(len(s), -1), s.past.mean(1),
                          s.future.reshape(len(s), -1), s.station[:, None]])

    x_train, x_test = table(train), table(test)
    prob = np.zeros((len(test), HORIZON), "float32")
    km = np.zeros_like(prob)
    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, verbose=-1)
    for h in range(HORIZON):
        known = ~np.isnan(train.open[:, h])
        clf = lgb.LGBMClassifier(**params).fit(x_train[known], train.open[known, h])
        prob[:, h] = clf.predict_proba(x_test)[:, 1]
        known_km = known & ~np.isnan(train.km_frac[:, h])
        reg = lgb.LGBMRegressor(**params).fit(x_train[known_km], train.km_frac[known_km, h])
        km[:, h] = np.clip(reg.predict(x_test), 0, 1)
    return prob, km


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(store.DEFAULT_DB))
    parser.add_argument("--out", default=str(DEFAULT_MODEL))
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-lightgbm", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    samples, station_index = build_samples(store.connect(args.db))
    train, val, test, info = split_by_season(samples)
    logger.info("Samples: train %d, val %d, test %d (%s)", len(train), len(val), len(test), info)

    scaler = Scaler.fit(train)
    models, epochs = [], []
    for seed in range(ENSEMBLE):
        model, best_epoch = fit(train, scaler, len(station_index), seed, MAX_EPOCHS, val)
        models.append(model)
        epochs.append(best_epoch)
    temperature = fit_temperature(models, scaler, val)
    prob, frac = predict(models, scaler, test, temperature)

    metrics = {"split": info, "stations": len(station_index),
               "samples": {"train": len(train), "val": len(val), "test": len(test)},
               "skinet": score(test, prob, frac),
               "persistence": score(test, *persistence(test))}
    if not args.skip_lightgbm:
        lgb_prob, lgb_km = lightgbm_reference(train, test)
        metrics["lightgbm"] = score(test, lgb_prob, lgb_km)
        metrics["blend_skinet_lightgbm"] = score(test, (prob + lgb_prob) / 2, (frac + lgb_km) / 2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(out.parent / "test_predictions.npz", prob=prob, km_frac=frac,
                        open=test.open, km_true=test.km_frac,
                        slug=test.meta["slug"].to_numpy(str), date=test.meta["date"].to_numpy(str),
                        km_total=test.meta["km_total"].to_numpy())
    for name in ("skinet", "lightgbm", "blend_skinet_lightgbm", "persistence"):
        if name in metrics:
            logger.info("%-21s %s", name, " | ".join(
                f"{k} acc {v['accuracy']:.3f} km {v['km_mae']:.2f}" for k, v in metrics[name].items()))
    if args.eval_only:
        return

    final_epochs = max(3, int(round(float(np.mean(epochs)))))
    logger.info("Fitting final model on every season for %d epochs", final_epochs)
    scaler = Scaler.fit(samples)
    final = [fit(samples, scaler, len(station_index), seed, final_epochs)[0] for seed in range(ENSEMBLE)]
    save(out, final, scaler, station_index, temperature,
         {"trained_through": str(samples.meta["date"].max()), "epochs": final_epochs, **info})
    logger.info("Saved %s", out)


if __name__ == "__main__":
    main()
