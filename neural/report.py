"""Build a self-contained HTML viewer: current forecast, reliability and backtest.

Usage:
    python -m neural.report            # writes neural/artifacts/report.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neural import store
from neural.model import DEFAULT_MODEL
from neural.predict import forecast

TEMPLATE = Path(__file__).with_name("report_template.html")
BACKTEST_HORIZONS = (1, 3, 7)


def calibration(prob: np.ndarray, actual: np.ndarray, horizon: int) -> list[dict]:
    """Observed open rate for each 10-point band of predicted probability."""
    known = ~np.isnan(actual[:, horizon - 1])
    p, y = prob[known, horizon - 1], actual[known, horizon - 1]
    bands = np.minimum((p * 10).astype(int), 9)
    return [{"predicted": round(float(p[bands == b].mean() * 100), 1),
             "observed": round(float(y[bands == b].mean() * 100), 1),
             "n": int((bands == b).sum())} for b in range(10) if (bands == b).any()]


def backtest(blob) -> dict:
    """Per station: what was forecast for each day 1, 3 and 7 days earlier, and what happened."""
    out = {}
    anchors = pd.to_datetime(blob["date"])
    for slug in np.unique(blob["slug"]):
        rows = np.where(blob["slug"] == slug)[0]
        frame = pd.DataFrame(index=pd.DatetimeIndex([]))
        for h in BACKTEST_HORIZONS:
            days = anchors[rows] + pd.Timedelta(days=h)
            part = pd.DataFrame({f"p{h}": blob["prob"][rows, h - 1] * 100,
                                 "open": blob["open"][rows, h - 1],
                                 "km": blob["km_true"][rows, h - 1] * blob["km_total"][rows],
                                 f"km{h}": blob["km_frac"][rows, h - 1] * blob["km_total"][rows]},
                                index=days)
            part = part[part["open"].notna()]
            frame = frame.combine_first(part)
        frame = frame.sort_index()
        clean = lambda col, digits: [None if pd.isna(v) else round(float(v), digits)  # noqa: E731
                                     for v in frame.get(col, pd.Series(dtype=float))]
        out[slug] = {"date": list(frame.index.strftime("%Y-%m-%d")),
                     "open": clean("open", 0), "km": clean("km", 1),
                     **{f"p{h}": clean(f"p{h}", 0) for h in BACKTEST_HORIZONS},
                     **{f"km{h}": clean(f"km{h}", 1) for h in BACKTEST_HORIZONS}}
    return out


def build(db=store.DEFAULT_DB, model_path=DEFAULT_MODEL, out: Path | None = None) -> Path:
    artifacts = Path(model_path).parent
    out = out or artifacts / "report.html"
    conn = store.connect(db)
    table = forecast(conn, model_path)
    stations = store.read(conn, "stations").set_index("slug")
    metrics = json.loads((artifacts / "metrics.json").read_text())
    # Show the scores obtained with forecast-like weather error, the honest ones.
    metrics = {**metrics, **metrics.get("with_forecast_error", {})}
    blob = np.load(artifacts / "test_predictions.npz")
    names = {slug: stations.loc[slug, "name"] for slug in np.unique(blob["slug"]) if slug in stations.index}
    data = {
        "anchor": table["anchor"].iloc[0],
        "forecast": table.to_dict("records"),
        "metrics": metrics,
        "calibration": {"1": calibration(blob["prob"], blob["open"], 1),
                        "7": calibration(blob["prob"], blob["open"], 7)},
        "backtest": backtest(blob),
        "names": names,
    }
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(store.DEFAULT_DB))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out")
    args = parser.parse_args()
    print(build(args.db, args.model, Path(args.out) if args.out else None))


if __name__ == "__main__":
    main()
